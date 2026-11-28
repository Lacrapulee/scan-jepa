"""Analyse statique de shell (bash/sh) via tree-sitter-bash.

Utilisé pour trois sources : les scripts (`build.sh`, `configure`…), les recettes
de Makefile, et les blocs `run:` des workflows CI. Pour chaque portée (script,
fonction shell, recette, step CI) on relève :
  - les commandes lancées (`xz -dc fichier`, `./build-aux/x.sh`, `make check`) ;
  - les lectures / écritures de fichiers par redirection (`< f`, `> f`, `>> f`) ;
  - des signaux de risque : `eval`, contenu pipé vers un shell (`curl … | sh`),
    commandes dont le nom est calculé (`$CMD args`).

RIEN n'est exécuté : on lit l'arbre syntaxique. Les variables ne sont remplacées
que lorsqu'elles ont une valeur littérale connue (`PAYLOAD="tests/x.xz"`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tree_sitter import Node

from .treesitter_common import line, parse_bytes, text, walk

# Builtins sans intérêt pour le graphe (eval, source et . sont traités à part)
SHELL_BUILTINS = {
    "echo", "printf", "cd", "pwd", "set", "unset", "export", "local", "readonly",
    "declare", "typeset", "return", "exit", "shift", "test", "[", "[[", "true",
    "false", ":", "read", "trap", "wait", "break", "continue", "getopts", "umask",
    "alias", "unalias", "hash", "type", "ulimit", "let", "shopt", "pushd", "popd",
}
# Préfixes qui lancent la commande suivante : `sudo sh x.sh`, `env A=1 make`
WRAPPERS = {"sudo", "env", "exec", "command", "nohup", "time", "nice", "xargs", "builtin"}
SHELLS = {"sh", "bash", "dash", "zsh", "ksh", "ash"}
INTERPRETERS = SHELLS | {"python", "python2", "python3", "perl", "ruby", "node", "pwsh",
                         "powershell", "php", "lua", "tclsh"}
MAX_NESTING = 3   # `sh -c "eval '…'"` : profondeur maximale d'analyse imbriquée

# Marqueurs posés à la place de ce qui n'est pas du shell littéral
PLACEHOLDER_PREFIX = "__SCANJEPA_"


@dataclass
class Command:
    name: str
    args: list[str | None]     # None = argument non littéral (variable inconnue…)
    lineno: int


@dataclass
class ShellScope:
    commands: list[Command] = field(default_factory=list)
    reads: list[tuple[str, int]] = field(default_factory=list)
    writes: list[tuple[str, int]] = field(default_factory=list)
    n_eval: int = 0
    n_pipe_to_shell: int = 0
    n_dynamic_commands: int = 0

    def merge(self, other: "ShellScope") -> None:
        self.commands += other.commands
        self.reads += other.reads
        self.writes += other.writes
        self.n_eval += other.n_eval
        self.n_pipe_to_shell += other.n_pipe_to_shell
        self.n_dynamic_commands += other.n_dynamic_commands


@dataclass
class ShellFunction:
    name: str
    lineno: int
    end_lineno: int
    scope: ShellScope


@dataclass
class ShellAnalysis:
    top: ShellScope
    functions: dict[str, ShellFunction]
    has_error: bool


def word_value(node: Node | None, env: dict[str, str]) -> str | None:
    """Valeur littérale d'un mot shell, ou None si elle dépend de l'exécution."""
    if node is None:
        return None
    t = node.type
    if t == "command_name":
        return word_value(node.named_children[0], env) if node.named_children else None
    if t in ("word", "number"):
        return text(node)
    if t == "raw_string":                      # 'texte'
        return text(node)[1:-1]
    if t in ("simple_expansion", "expansion"):  # $VAR, ${VAR}
        names = [c for c in node.named_children if c.type == "variable_name"]
        if len(node.named_children) == 1 and names:
            return env.get(text(names[0]))
        return None                             # ${VAR:-def}, ${#VAR}…
    if t in ("string", "concatenation"):        # "a $B c", a/$B.txt
        parts = []
        for c in node.named_children:
            value = text(c) if c.type == "string_content" else word_value(c, env)
            if value is None:
                return None
            parts.append(value)
        if t == "string" and not node.named_children:
            return text(node)[1:-1]
        return "".join(parts)
    return None


def _redirect_operator(node: Node) -> str:
    return "".join(text(c) for c in node.children if not c.is_named)


class ShellAnalyzer:
    def analyze(self, source: bytes, env: dict[str, str] | None = None,
                base_line: int | None = None, depth: int = 0) -> ShellAnalysis:
        """base_line : pour un extrait (recette, step CI), numéro de ligne de son
        début dans le fichier d'origine."""
        root = parse_bytes(source, "bash")
        env = dict(env or {})
        self._collect_assignments(root, env)
        top, functions = ShellScope(), {}
        self._walk([root], top, env, functions, base_line, depth)
        return ShellAnalysis(top, functions, root.has_error)

    # --- variables ----------------------------------------------------------
    @staticmethod
    def _collect_assignments(root: Node, env: dict[str, str]) -> None:
        """`VAR=valeur` littérales, n'importe où dans le script (la dernière gagne)."""
        def on_node(n: Node) -> bool:
            if n.type == "variable_assignment":
                name = n.child_by_field_name("name")
                value = word_value(n.child_by_field_name("value"), env)
                if name is not None and value is not None:
                    env[text(name)] = value
                return False
            return True
        walk([root], set(), on_node)

    # --- parcours -----------------------------------------------------------
    def _walk(self, nodes: list[Node], scope: ShellScope, env: dict[str, str],
              functions: dict[str, ShellFunction], base_line: int | None,
              depth: int) -> None:
        def lineno(n: Node) -> int:
            return base_line + n.start_point[0] if base_line is not None else line(n)

        def on_node(n: Node) -> bool:
            t = n.type
            if t == "function_definition":
                name = word_value(n.child_by_field_name("name"), env)
                body = n.child_by_field_name("body")
                fscope = ShellScope()
                if body is not None:
                    self._walk([body], fscope, env, functions, base_line, depth)
                if name:
                    end = (base_line + n.end_point[0]) if base_line is not None \
                        else n.end_point[0] + 1
                    functions[name] = ShellFunction(name, lineno(n), end, fscope)
                return False
            if t == "command":
                self._command(n, scope, env, lineno(n), depth)
            elif t == "file_redirect":
                op = _redirect_operator(n)
                dest = word_value(n.child_by_field_name("destination"), env)
                if dest and not dest.isdigit() and not op.endswith("&"):
                    if ">" in op:
                        scope.writes.append((dest, lineno(n)))
                    elif "<" in op:
                        scope.reads.append((dest, lineno(n)))
            elif t == "pipeline":
                cmds = [c for c in n.named_children if c.type == "command"]
                for c in cmds[1:]:  # `… | sh` : du contenu est EXÉCUTÉ comme script
                    name = word_value(c.child_by_field_name("name"), env)
                    positional = [a for a in c.children_by_field_name("argument")
                                  if not text(a).startswith("-")]
                    if name in INTERPRETERS and not positional:
                        scope.n_pipe_to_shell += 1
            return True
        walk(nodes, set(), on_node)

    def _command(self, node: Node, scope: ShellScope, env: dict[str, str],
                 lineno: int, depth: int) -> None:
        name = word_value(node.child_by_field_name("name"), env)
        args = [word_value(a, env) for a in node.children_by_field_name("argument")]
        # Préfixes : `sudo sh x.sh` → la vraie commande est `sh x.sh`
        while name in WRAPPERS:
            i = next((i for i, a in enumerate(args)
                      if a is not None and not a.startswith("-") and "=" not in a), None)
            if i is None:
                return
            name, args = args[i], args[i + 1:]
        if name is None or name.startswith(PLACEHOLDER_PREFIX) or "$" in name:
            scope.n_dynamic_commands += 1   # `$CMD args` : nom calculé à l'exécution
            return
        if name == "eval":
            scope.n_eval += 1
            if args and all(a is not None for a in args):
                self._nested(" ".join(args), scope, env, lineno, depth)
            return
        if name in SHELLS and "-c" in args:   # `sh -c "…"` : code en ligne
            i = args.index("-c")
            if i + 1 < len(args) and args[i + 1] is not None:
                self._nested(args[i + 1], scope, env, lineno, depth)
        scope.commands.append(Command(name, args, lineno))

    def _nested(self, code: str, scope: ShellScope, env: dict[str, str],
                lineno: int, depth: int) -> None:
        if depth >= MAX_NESTING:
            return
        nested = self.analyze(code.encode(), env, base_line=lineno, depth=depth + 1)
        # Tout le code imbriqué est attribué à la ligne de la commande englobante
        for c in nested.top.commands:
            c.lineno = lineno
        scope.merge(nested.top)
