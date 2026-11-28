def helper():
    return _private()


def _private():
    return 1


class Engine:
    def __init__(self):
        self.reset()

    def reset(self):
        helper()

    def run(self):
        def step():
            # `self` capturé par fermeture depuis la méthode englobante
            return self.reset()

        step()
        print("done")  # builtin : non résolu


CONFIG_FILE = "settings.toml"  # relatif au dossier pkg/ → pkg/settings.toml
