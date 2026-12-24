"""serve/vision/elastic.py - vision encoder lifecycle and elastic lending (P11 server split part A).

Moved from serve/server.py: _vision_lends, _vision_up, _vision_active, _vision_keep_hot, _vision_idle_down,
start_vision_idle.  Service keeps thin delegating methods so callers and tests do not change.
"""

import contextlib
import threading
import time


class VisionLifecycle:
    """Vision encoder lifecycle management for elastic QFN encoders."""

    def __init__(self, service):
        """Initialize with the Service instance that owns the vision encoder."""
        self.service = service

    def _vision_lends(self) -> bool:
        """The QFN engine lends CUDA0's VRAM to the elastic encoder with VLEND / VRECLAIM (its INFO says so), so the
        encoder can start and stop while batch slots decode; without it the engine only takes VRAM between requests."""
        return (getattr(self.service.vision, "elastic", False) and hasattr(self.service.engine, "vision_lend")
                and str(getattr(self.service.engine, "info", {}).get("vision_lend") or "") == "1")

    def _vision_up(self):
        """The image turn's start for an elastic QFN encoder that is not running.  With a lending engine (VLEND) the
        caller holds its own FIFO place only: CUDA0's expert cache keeps elastic_mib free at its next quiet moment
        while the batch slots decode, then the encoder starts.  Without one the caller holds every FIFO place (no
        conversation decodes, the engine takes the VRAM command between requests) - except on a slot_admit engine,
        whose caller holds its own place only, so the command can meet decoding slots and be refused ("not while
        batch slots are decoding"; the refusal path starts the encoder anyway - an on-card look is owed).  If the
        cache cannot shrink (an engine that neither lends nor has --vram-elastic), the encoder starts anyway, as a
        resident one would."""
        from serve.server import LendTimeout

        v = self.service.vision
        if not getattr(v, "elastic", False) or v.alive():
            return
        t0, room = time.time(), ""
        if self._vision_lends() and self.service._engine_ready():
            # the engine may hold its raised floor after ANY VLEND (a refusal can leave the give half-done), so the
            # idle stop must send VRECLAIM even when the lend itself was refused
            self.service.vision_held = True
            # PLAN-vision-fast-start review 3: WHEN the command goes out and when its answer comes back - the line
            # pairs with the engine's "read by the stdin reader" line, so a wait between the two can be placed
            t_lend = time.monotonic()
            print(f"[saguaro] images: VLEND {v.elastic_mib} MiB sent to the engine (its VLENT line answers)",
                  flush=True)
            tries = 0
            while True:
                tries += 1
                try:
                    out = self.service.engine.vision_lend(v.elastic_mib)   # waits for the engine's VLENT line
                    print(f"[saguaro] images: VLENT after {(time.monotonic() - t_lend) * 1000:.0f} ms "
                          f"({out.get('cache_mib')} MiB mapped)", flush=True)
                    room = (f"the expert cache keeps {v.elastic_mib} MiB free for it "
                            f"({out.get('cache_mib')} MiB left mapped); ")
                    break
                except LendTimeout as e:
                    waited = (time.monotonic() - t_lend) * 1000
                    if tries == 1:
                        # review 4: keep the 45 s timeout, but on a timeout wait once more - the engine reads VLEND on
                        # its own thread now and answers at the next settle, so the first 45 s only covers a read that
                        # genuinely cannot pause yet; a second no-answer is the engine, not a queue (which is fixed)
                        print(f"[saguaro] images: no VLENT after {waited:.0f} ms ({e}); waiting for the engine once more",
                              flush=True)
                        t_lend = time.monotonic()
                        continue
                    # a lending engine that will not answer: the encoder is never started on a card with no room (the
                    # engine did not say vision_lend=0, so this is not the resident start-anyway path)
                    print(f"[saguaro] images: still no VLENT after another {waited:.0f} ms; the image encoder is not "
                          f"started without room", flush=True)
                    raise ValueError(f"the engine made no room for the image encoder ({e})") from None
                except ValueError as e:
                    # an ERR refusal (the engine is alive and says "no room"): start it anyway, as a resident one would
                    print(f"[saguaro] images: the lend was refused after {(time.monotonic() - t_lend) * 1000:.0f} ms "
                          f"({e})", flush=True)
                    room = f"the expert cache did not make room for it ({e}); "
                    break
        elif hasattr(self.service.engine, "vram_reserve") and self.service._engine_ready():
            try:
                out = self.service.engine.vram_reserve(v.elastic_mib)
                self.service.vision_held = True
                room = (f"the expert cache keeps {v.elastic_mib} MiB free for it "
                        f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left); ")
            except ValueError as e:
                room = f"the expert cache did not make room for it ({e}); "
            if self.service.vision_held:
                time.sleep(0.2)      # the free-VRAM counter shows the cache's release a moment later
        if not self.service.vision_held and hasattr(self.service.engine, "vision_room") and not self.service.engine.vision_room():
            # neither lend path is configured on this engine (no "INFO vision_lend=1" from the give path, no
            # --vram-elastic behind the VRAM command - its own start facts, serve/qfn_engine's vision_room): the
            # encoder would start onto a card with nothing to give it, which is how the reader got SIGKILLed
            # (U6's ./ref/vision-fail.log) - refuse the picture with a plain error instead
            raise ValueError("this engine lends the picture encoder nothing: no batch slots to give room from "
                             "and not started with --vram-elastic (its INFO says neither) - run the setup again "
                             "or add \"vram_elastic\": true")
        v.restart()
        print(f"[saguaro] images: {room}the image encoder started in {time.time() - t0:.1f} s", flush=True)

    @contextlib.contextmanager
    def _vision_active(self):
        """The encode region: the shared encoder's lend/reclaim bracket; QFN's elastic reader needs none (its up and
        down are this service's, around the encode)."""
        active = getattr(self.service.vision, "active", None)
        if active is None:
            yield self.service.vision
        else:
            with active():
                yield self.service.vision

    def _vision_keep_hot(self):
        """The cheap-restart state after an idle stop: the elastic reader's weight files held in the OS file cache
        for elastic_keep_s (the process itself cannot idle without GPU memory - see the Vision class).  It costs no
        VRAM, so it outlives the stop; the VRAM (VRECLAIM) already went back at elastic_idle_s."""
        keep_hot = getattr(self.service.vision, "keep_hot", None)
        if keep_hot is not None:
            try:
                keep_hot()
            except Exception as e:                    # a cold restart is the fallback, never a failed stop
                print(f"[saguaro] images: keeping the encoder's weights hot: {e}", flush=True)

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops and the expert cache takes its VRAM back:
        "down", "busy" (an encode is running, or with a non-lending engine a request holds the engine, or a picture
        came more recently) or "nothing"."""
        v = self.service.vision
        if not getattr(v, "elastic", False) or not (self.service.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.service.last_image_at < v.elastic_idle_s:
            return "busy"
        if self._vision_lends():
            # VRECLAIM works while the slots decode: only an encode on the encoder itself may not run under it
            if not self.service._vision_enc.acquire(blocking=False):
                return "busy"
            try:
                v.unload()
                if self.service.vision_held and self.service._engine_ready():
                    out = self.service.engine.vision_reclaim()
                    print(f"[saguaro] images: the image encoder stopped after {v.elastic_idle_s:g} s without a "
                          f"picture; the expert cache took its VRAM back ({out.get('cache_mib')} MiB mapped)",
                          flush=True)
                self.service.vision_held = False
                self._vision_keep_hot()
                return "down"
            finally:
                self.service._vision_enc.release()
        if not self.service.fifo.acquire(blocking=False):     # every place, nobody even queued: the engine takes no answer now
            return "busy"
        try:
            v.unload()
            if self.service.vision_held and hasattr(self.service.engine, "vram_reserve") and self.service._engine_ready():
                out = self.service.engine.vram_reserve(0)
                print(f"[saguaro] images: the image encoder stopped after {v.elastic_idle_s:g} s without a picture; "
                      f"the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                      f"{out.get('expert_cache_full_mib')} MiB)", flush=True)
            self.service.vision_held = False
            self._vision_keep_hot()
            return "down"
        finally:
            self.service.fifo.release()

    def start_vision_idle(self):
        """The idle-stop thread for an elastic encoder (does nothing for every other vision setup)."""
        v = self.service.vision
        if not getattr(v, "elastic", False):
            return
        print(f"[saguaro] images: the image encoder starts with the first picture and stops after {v.elastic_idle_s:g} s "
              f"without one (its weights stay hot for {getattr(v, 'elastic_keep_s', 0):g} s for a cheap restart); while "
              f"it runs the expert cache keeps {v.elastic_mib} MiB free for it", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.elastic_idle_s / 4)))
                try:
                    self._vision_idle_down()
                except Exception as e:                 # tried again at the next tick; the thread keeps running
                    print(f"[saguaro] images: stopping the idle image encoder: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()
