import pkg.core
from pkg import helper as h
from .core import Engine


def build():
    e = Engine()      # -> Engine.__init__
    e.run()           # type de `e` inconnu : non résolu
    return h()        # -> helper, via le ré-export de pkg/__init__.py


def use_module():
    return pkg.core.helper()


async def fetch():
    await something()  # nom inconnu : non résolu
