"""llama-server lifecycle and the /completion call (docs/04, "Serving": llama.cpp at one pinned commit).

One server per profile: -np N slots and -c N x 64K, since llama.cpp splits -c across slots. Every attempt is
pinned to one slot (id_slot), whose KV cache holds that attempt's prefix, so the host-RAM prompt cache
(--cache-ram) cannot help and is turned off; by default it copies idle slots into up to 8 GiB of memory. Every
other server setting is the pinned commit's default, the same for all profiles.
"""

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request

from qtrace.agent.episode import InfraFault

HEALTH_WAIT_S = 600


def completion(url, body, timeout):
    """POST /completion with token ids; a connection fault is an InfraFault (the attempt is rerun)."""
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise InfraFault(f"server: {type(e).__name__}: {e}") from e


class LlamaServer:
    def __init__(self, binary, gguf, slots, ctx, port, log):
        self.binary, self.gguf, self.slots, self.ctx, self.port, self.log = binary, gguf, slots, ctx, port, log
        self.url = f"http://127.0.0.1:{port}"
        self.proc, self.lock, self.stopping = None, threading.Lock(), False

    def argv(self):
        return [str(self.binary), "-m", str(self.gguf), "-c", str(self.slots * self.ctx), "-np", str(self.slots),
                "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(self.port), "--no-webui"]

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=2) as r:
            return json.load(r)

    def start(self):
        """Start and wait for /health, then check /props serves this GGUF with the slot count and context asked."""
        try:  # a server left over from a killed run would otherwise answer for this profile
            self._get("/health")
            raise RuntimeError(f"port {self.port} already answers: stop that llama-server first")
        except OSError:
            pass
        argv = self.argv()
        with open(self.log, "a") as f:
            f.write(f"\n# {' '.join(argv)}\n")
            # own session: a terminal Ctrl-C reaches only the runner, which stops the server in order
            self.proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(HEALTH_WAIT_S):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.proc.returncode}); see {self.log}")
            try:
                if self._get("/health").get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            self.proc.terminate()
            raise RuntimeError(f"llama-server did not become healthy in {HEALTH_WAIT_S} s")
        props = self._get("/props")
        got = (props.get("model_path"), props.get("total_slots"),
               (props.get("default_generation_settings") or {}).get("n_ctx"))
        want = (str(self.gguf), self.slots, self.ctx)
        if got != want:
            self.proc.terminate()
            raise RuntimeError(f"server on port {self.port} serves {got}, expected {want}")

    def stop(self):
        with self.lock:  # never interleaves with a restart in ensure_alive, so no server is orphaned
            self.stopping = True
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:  # with a /completion in flight it logs "cleaning up" but does not exit until killed
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()

    def ensure_alive(self):
        """Restart after a crash (an infrastructure fault), unless the run is shutting down."""
        with self.lock:
            if self.proc is not None and self.proc.poll() is not None and not self.stopping:
                self.start()
