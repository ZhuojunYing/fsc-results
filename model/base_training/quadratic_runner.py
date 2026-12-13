"""Compatibility adapter for the original protected/released quadratic trainer."""
import ast
from functools import lru_cache
import inspect
import textwrap
from types import SimpleNamespace
from model import native
from model import reward_router as routing

@lru_cache(maxsize=1)
def run_function():
    """Private native tabu adapter, retaining protected/released Adam exactly."""
    from model.quadratic import decode, install_plan
    from model.base_training import tabu
    from model.base_training import reward_objective as structured
    proxy=SimpleNamespace(coordinates=routing.coordinates,decode=decode,physical=routing.physical)
    adam_namespace=dict(vars(structured),routing=proxy)
    for f in (structured.adam_init,structured.adam_step):
        exec(compile(ast.parse(textwrap.dedent(inspect.getsource(f))),
            structured.__file__+'::noisy_quadratic','exec'),adam_namespace)
    namespace=dict(vars(tabu),Controller=native.Controller,pack=native.key_array,
        plan_pool=native.plan_pool,plan_key=native.plan_key,install_plan=install_plan,
        masks_for=routing.masks_for,_adam_init=adam_namespace['adam_init'],_adam_step=adam_namespace['adam_step'])
    for f in (tabu.advance,tabu.run):
        exec(compile(ast.parse(textwrap.dedent(inspect.getsource(f))),
            tabu.__file__+'::noisy_quadratic','exec'),namespace)
    advance=namespace['advance']
    def step(s,o):
        native.refresh_training_bank(s,o)
        advance(s,o)
    namespace['advance']=step
    return namespace['run']
