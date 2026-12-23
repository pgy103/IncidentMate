"""로컬 Ollama 서버 연결, 모델 호출, 상태 확인, 오류 처리를 담당한다.

연결 설정은 이 파일에서만 관리한다. API Key는 사용하지 않는다.
"""

import os
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
import ollama

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:4b-instruct"
DEFAULT_TEMPERATURE = 0.1
NUM_CTX = 8192  # 정책, 대화, 접수서가 모두 들어가는 크기
MAX_OUTPUT_TOKENS = 1200
KEEP_ALIVE = "30m"  # 시연 중 모델이 메모리에서 내려가지 않게 한다.
TIMEOUT_SECONDS = 120.0
STATUS_TIMEOUT_SECONDS = 3.0


class LLMError(Exception):
    """화면에 그대로 보여줄 수 있는 한국어 오류."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Reply:
    content: str
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    seconds: float = 0.0
    truncated: bool = False


@dataclass(frozen=True)
class Status:
    state: str  # ready: 사용 가능 / loading: 모델 준비 중 / missing: 모델 없음 / error: 연결 실패
    message: str = ""


def _local_host(value: str) -> str:
    """신고 내용이 외부로 나가지 않도록 이 컴퓨터의 주소만 허용한다."""
    parts = urlsplit(value if "://" in value else f"http://{value}")
    name = "127.0.0.1" if parts.hostname in ("0.0.0.0", "localhost", "127.0.0.1") else parts.hostname
    if name not in ("127.0.0.1", "::1"):
        raise LLMError("REMOTE_HOST", "OLLAMA_HOST에는 이 컴퓨터의 주소(127.0.0.1)만 사용할 수 있습니다.")
    name = f"[{name}]" if ":" in name else name
    return f"http://{name}:{parts.port or 11434}"


class OllamaClient:
    def __init__(self, host: str | None = None, model: str | None = None, temperature: float | None = None):
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL
        if self.model.endswith(("-cloud", ":cloud")):
            raise LLMError("CLOUD_MODEL", "클라우드 모델은 사용할 수 없습니다. OLLAMA_MODEL에 로컬 모델을 지정해 주세요.")
        self.host = _local_host(host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST)
        try:
            self.temperature = float(os.environ.get("TEMPERATURE") or DEFAULT_TEMPERATURE) if temperature is None else temperature
        except ValueError:
            self.temperature = DEFAULT_TEMPERATURE
        # 프록시 설정과 리디렉션을 무시해 요청이 로컬 서버를 벗어나지 않게 한다.
        options = {"host": self.host, "trust_env": False, "follow_redirects": False}
        self._client = ollama.Client(timeout=httpx.Timeout(TIMEOUT_SECONDS, connect=STATUS_TIMEOUT_SECONDS), **options)
        self._status_client = ollama.Client(timeout=STATUS_TIMEOUT_SECONDS, **options)
        self._preload_lock = threading.Lock()

    # ---- 상태

    def status(self) -> Status:
        """서버, 모델 설치 여부, 메모리 적재 여부를 실제로 조회한다."""
        try:
            installed = {item.model for item in self._status_client.list().models}
            if self._full_name not in installed:
                return Status("missing", self._missing_message)
            loaded = {item.model for item in self._status_client.ps().models}
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError, ValueError):
            return Status("error", "Ollama에 연결할 수 없습니다. Ollama 앱이 실행 중인지 확인해 주세요.")
        return Status("ready") if self._full_name in loaded else Status("loading", "모델을 메모리에 올리는 중입니다.")

    @property
    def _full_name(self) -> str:
        return self.model if ":" in self.model else f"{self.model}:latest"

    @property
    def _missing_message(self) -> str:
        return f"AI 모델({self.model})이 설치되어 있지 않습니다. 터미널에서 ollama pull {self.model} 을 한 번 실행해 주세요."

    def preload(self) -> None:
        """모델을 백그라운드에서 미리 올린다. 이미 진행 중이면 아무것도 하지 않는다."""
        if not self._preload_lock.acquire(blocking=False):
            return

        def load():
            try:
                self._client.chat(self.model, messages=[], keep_alive=KEEP_ALIVE, options={"num_ctx": NUM_CTX})
            except (ollama.ResponseError, httpx.HTTPError, ConnectionError):
                pass  # 상태는 status()가 실제로 조회해 알린다.
            finally:
                self._preload_lock.release()

        threading.Thread(target=load, daemon=True).start()

    # ---- 호출

    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> Reply:
        started = time.perf_counter()
        try:
            response = self._client.chat(
                self.model,
                messages=messages,
                tools=tools,
                format=schema,
                keep_alive=KEEP_ALIVE,
                options={"temperature": self.temperature, "num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT_TOKENS},
            )
        except httpx.TimeoutException as error:
            raise LLMError("TIMEOUT", "로컬 AI의 응답이 너무 오래 걸려 중단했습니다. 다시 시도해 주세요.") from error
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise LLMError("MODEL_MISSING", self._missing_message) from error
            raise LLMError("SERVER", f"Ollama에서 오류가 발생했습니다. (HTTP {error.status_code}) 다시 시도해 주세요.") from error
        except (httpx.HTTPError, ConnectionError) as error:
            raise LLMError("CONNECTION", "Ollama에 연결할 수 없습니다. Ollama 앱을 실행한 뒤 다시 시도해 주세요.") from error
        except ValueError as error:
            raise LLMError("BAD_RESPONSE", "로컬 AI의 응답을 읽을 수 없습니다. 다시 시도해 주세요.") from error
        calls = [(call.function.name, dict(call.function.arguments)) for call in response.message.tool_calls or []]
        return Reply(
            content=(response.message.content or "").strip(),
            tool_calls=calls,
            seconds=time.perf_counter() - started,
            truncated=response.done_reason == "length",
        )
