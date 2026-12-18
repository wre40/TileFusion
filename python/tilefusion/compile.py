from functools import update_wrapper

from ._tilefusion import Compiled, Tensor

__all__ = ["compile"]


class _CompiledCallable(Compiled):
    def __init__(self, fn, cuda_graph: bool):
        super().__init__(cuda_graph)
        update_wrapper(self, fn, updated=())

    def _trace(self, inputs):
        result = self.__wrapped__(*inputs)
        self._single = isinstance(result, Tensor)
        if self._single:
            return [result]
        if not isinstance(result, tuple) or not all(isinstance(x, Tensor) for x in result):
            raise TypeError("compiled functions must return a Tensor or a tuple of Tensors")
        return result

    def __call__(self, *inputs: Tensor) -> Tensor | tuple[Tensor, ...]:
        if self.compile_count() == 0:
            self.trace(inputs, self._trace)
        outputs = self.run(inputs)
        return outputs[0] if self._single else tuple(outputs)


def compile(fn=None, *, cuda_graph: bool = True, dynamic: bool = False):
    """Trace a fixed signature of positional tensor arguments on the first call."""
    if dynamic:
        raise NotImplementedError("only static training signatures are supported")

    def decorate(function):
        return _CompiledCallable(function, cuda_graph)

    return decorate if fn is None else decorate(fn)
