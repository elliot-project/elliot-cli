from abc import ABC, abstractmethod
from pathlib import Path


class BaseModelAdapter(ABC):
    """Abstract base class for model adapters.

    Translates a model path/config into engine-specific argument strings
    passed on the command line. The built-in execution path consumes these
    through :class:`DefaultHFAdapter` (rendered into ``template.sbatch`` by
    the scheduler); contrib suites consume :meth:`to_contrib_flags` via their
    ``detect_model_flags()``.

    Example::

        class HFModelAdapter(BaseModelAdapter):
            def __init__(self, path: str, trust_remote_code: bool = True):
                self._path = path
                self._trust = trust_remote_code

            @property
            def model_path(self) -> str:
                return self._path

            def to_lm_eval_args(self) -> str:
                return f"pretrained={self._path},trust_remote_code={self._trust}"

            def to_lmms_eval_args(self) -> str:
                return f"pretrained={self._path}"
    """

    @property
    @abstractmethod
    def model_path(self) -> str | Path:
        """Path to the model weights or HuggingFace repo ID."""

    @abstractmethod
    def to_lm_eval_args(self) -> str:
        """Return the ``--model_args`` string for lm-eval-harness.

        Example: ``"pretrained=/path/to/model,trust_remote_code=True"``
        """

    @abstractmethod
    def to_lmms_eval_args(self) -> str:
        """Return the ``--model_args`` string for lmms-eval.

        Example: ``"pretrained=/path/to/model"``
        """

    def to_evalchemy_args(self) -> str:
        """Return the ``--model_args`` string for the evalchemy engine.

        Defaults to the lm-eval string (evalchemy is a forked lm-eval).
        """
        return self.to_lm_eval_args()

    def to_contrib_flags(self) -> str | None:
        """Return the model-type flag for contrib suite routing.

        This is the value returned by ``detect_model_flags()`` in
        ``suite.py``.  Override to distinguish between inference backends
        for the same benchmark (e.g. ``"vision_reasoner"`` vs ``"qwen2"``).

        Returns ``None`` by default (no model-type distinction needed).
        """
        return None


class DefaultHFAdapter(BaseModelAdapter):
    """Built-in HuggingFace adapter — the single source of the engine
    ``--model_args`` strings rendered into ``template.sbatch``.

    The scheduler instantiates it once per run with the literal bash
    placeholder ``$model_path`` (each CSV row substitutes its model at
    runtime on the compute node); ``extra_args`` carries run-level additions
    such as quantization (``",load_in_4bit=True"``). Per-model argument
    differentiation arrives with the plugin-protocol ``eval_args`` channel.
    """

    def __init__(
        self,
        model_path: str | Path = "$model_path",
        *,
        trust_remote_code: bool = True,
        extra_args: str = "",
    ) -> None:
        self._path = model_path
        self._trust = trust_remote_code
        self._extra = extra_args

    @property
    def model_path(self) -> str | Path:
        return self._path

    def to_lm_eval_args(self) -> str:
        return f'pretrained="{self._path}",trust_remote_code={self._trust}{self._extra}'

    def to_lmms_eval_args(self) -> str:
        # $_lmms_extra_args is set by template.sbatch on the node: device
        # placement plus per-family hooks.
        return f"pretrained={self._path}$_lmms_extra_args{self._extra}"

    def to_evalchemy_args(self) -> str:
        return f"trust_remote_code={self._trust},pretrained={self._path}{self._extra}"


class VLLMAdapter(BaseModelAdapter):
    """vLLM backend adapter for lmms-eval (``--model vllm``) and lm-eval-harness.

    Builds a self-contained ``--model_args`` string — unlike
    :class:`DefaultHFAdapter`, it never references template.sbatch's
    ``$_lmms_extra_args`` (which defaults to ``device_map=auto``, not a vLLM
    argument).
    """

    def __init__(
        self,
        model_path: str | Path = "$model_path",
        *,
        trust_remote_code: bool = True,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_num_seqs: int = 512,
        max_model_len: int | None = None,
        max_new_tokens: int | None = 16,
        chat_template: str | None = None,
        enforce_eager: bool = False,
        extra_args: str = "",
    ) -> None:
        self._path = model_path
        self._trust = trust_remote_code
        self._tp = tensor_parallel_size
        self._gmu = gpu_memory_utilization
        self._mns = max_num_seqs
        self._mml = max_model_len
        self._mnt = max_new_tokens
        self._chat_template = chat_template
        self._enforce_eager = enforce_eager
        self._extra = extra_args

    @property
    def model_path(self) -> str | Path:
        return self._path

    def to_lm_eval_args(self) -> str:
        args = (
            f'pretrained="{self._path}",'
            f"tensor_parallel_size={self._tp},"
            f"gpu_memory_utilization={self._gmu},"
            f"trust_remote_code={self._trust}"
        )
        if self._mml is not None:
            args += f",max_model_len={self._mml}"
        if self._enforce_eager:
            args += ",enforce_eager=True"
        return args + self._extra

    def to_lmms_eval_args(self) -> str:
        args = (
            f"model={self._path},"
            f"tensor_parallel_size={self._tp},"
            f"gpu_memory_utilization={self._gmu},"
            f"max_num_seqs={self._mns}"
        )
        if self._mml is not None:
            args += f",max_model_len={self._mml}"
        if self._mnt is not None:
            args += f",max_new_tokens={self._mnt}"
        if self._chat_template:
            args += f",chat_template={self._chat_template}"
        if self._enforce_eager:
            args += ",enforce_eager=True"
        return args + self._extra
