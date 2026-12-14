"""Local 19-channel prepared-data replay. EEG enters the student alone.

This is a real-time-paced research replay, not a raw hardware acquisition UI.
Reference EEG reaches only RollingEvaluator and optional display traces.
"""

import argparse
import asyncio
import time
from pathlib import Path

import numpy as np
import torch

from .models import build_model

CHANNELS = (
    "FP1",
    "FP2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz",
)


def _snr(signal, error):
    if signal <= 0:
        return None
    if error == 0:
        return "infinity"
    return float(10 * np.log10(signal / error))


class RollingEvaluator:
    """Stored reference evaluator with no access to or influence over the model."""

    def __init__(self, window=1024):
        self.window = window
        self.reset()

    def reset(self):
        self.reference = np.empty((19, 0), np.float64)
        self.prediction = np.empty((19, 0), np.float64)
        self.signal_energy = np.zeros(19)
        self.error_energy = np.zeros(19)
        self.scored_samples = 0

    def update(self, prediction, reference):
        y = np.asarray(prediction, np.float64)
        s = np.asarray(reference, np.float64)
        if y.shape != s.shape or y.ndim != 2 or y.shape[0] != 19:
            raise ValueError("Evaluator requires matching 19,T arrays")
        if not np.isfinite(y).all() or not np.isfinite(s).all():
            raise ValueError("Evaluator waveforms must be finite")
        self.reference = np.concatenate((self.reference, s), -1)[:, -self.window :]
        self.prediction = np.concatenate((self.prediction, y), -1)[:, -self.window :]
        self.signal_energy += (s * s).sum(-1)
        self.error_energy += ((y - s) ** 2).sum(-1)
        self.scored_samples += s.shape[-1]

    def metrics(self):
        available = self.reference.shape[-1] >= self.window
        if available:
            signal = (self.reference**2).sum(-1)
            error = ((self.prediction - self.reference) ** 2).sum(-1)
            rolling = [_snr(s, e) for s, e in zip(signal, error)]
            pooled = _snr(signal.sum(), error.sum())
        else:
            rolling, pooled = [None] * 19, None
        return dict(
            scored_samples=self.scored_samples,
            rolling_samples=self.reference.shape[-1],
            rolling_ready=available,
            rolling_snr_db=rolling,
            pooled_rolling_snr_db=pooled,
            cumulative_snr_db=[_snr(s, e) for s, e in zip(self.signal_energy, self.error_energy)],
            pooled_cumulative_snr_db=_snr(self.signal_energy.sum(), self.error_energy.sum()),
        )


class IdentityStudent:
    def step(self, eeg_chunk, state=None, channel_mask=None):
        return eeg_chunk, {"samples": (state or {}).get("samples", 0) + eeg_chunk.shape[-1]}


def load_arrays(path):
    """Load only declared prepared waveform arrays, with no object unpickling."""
    with np.load(path, allow_pickle=False) as data:
        key = "x" if "x" in data else "raw" if "raw" in data else None
        if key is None:
            raise ValueError("Prepared NPZ requires x (or raw), shape 19,T or N,19,T")
        eeg = np.asarray(data[key], np.float32)
        reference_key = next((name for name in ("target", "clean") if name in data), None)
        reference = None if reference_key is None else np.asarray(data[reference_key], np.float32)
        if (
            "sample_rate" not in data
            or np.asarray(data["sample_rate"]).shape != ()
            or float(data["sample_rate"]) != 200
        ):
            raise ValueError("UI requires explicit scalar sample_rate=200 for prepared data")
        if reference is not None:
            if "reference_kind" not in data or np.asarray(data["reference_kind"]).shape != ():
                raise ValueError(
                    "Stored references require explicit scalar reference_kind provenance"
                )
            kind = str(data["reference_kind"].item())
            if kind not in ("paired", "controlled", "controlled_challenge"):
                raise ValueError(
                    "Native preservation proxies cannot be used as clean-reference SNR truth"
                )
        if "mask" in data:
            declared_mask = np.asarray(data["mask"], dtype=bool)
            records = eeg.shape[0] if eeg.ndim == 3 else 1
            if declared_mask.shape not in ((19,), (records, 19)) or not declared_mask.all():
                raise ValueError(
                    "The 19-channel replay requires all 19 electrodes; missing rows cannot be fabricated"
                )
    if eeg.ndim == 2:
        eeg = eeg[None]
        if reference is not None:
            reference = reference[None]
    if eeg.ndim != 3 or eeg.shape[1] != 19 or eeg.shape[-1] < 20:
        raise ValueError("Expected at least 20 samples in prepared N,19,T data")
    if not np.isfinite(eeg).all() or (
        reference is not None and (reference.shape != eeg.shape or not np.isfinite(reference).all())
    ):
        raise ValueError("Prepared waveforms must be finite and shape aligned")
    return eeg, reference


def load_student(checkpoint=None, *, identity=False, allow_unqualified=False):
    if identity:
        if checkpoint is not None:
            raise ValueError("Choose an explicit checkpoint or identity mode")
        return IdentityStudent(), "IDENTITY CONTROL: no artifact removal"
    if checkpoint is None:
        raise ValueError("A checkpoint is required; use --identity explicitly for the control")
    # Selected inference checkpoints contain tensors/config only. Resume checkpoints
    # with Python/NumPy optimizer objects are deliberately not accepted here.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    qualified = payload.get("qualified") is True
    if not qualified and not allow_unqualified:
        raise ValueError(
            "Checkpoint is unqualified; explicitly use --allow-unqualified for research replay"
        )
    config = payload["config"]
    # Spatial models fix their encoder width at 64; configs produced by older
    # checkpoints may omit the field, so use the architecture's own default.
    model = build_model(
        config["architecture"],
        channels=19,
        features=config.get("features"),
        hidden=config.get("hidden", 64),
    )
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    label = "Qualified student checkpoint" if qualified else "UNQUALIFIED RESEARCH CHECKPOINT"
    return model, label


class ReplaySession:
    """State belongs to one browser connection; no target is passed to step()."""

    def __init__(self, eeg, reference, model, label, packet_samples=20, warmup=512):
        self.eeg, self.reference = eeg, reference
        self.model, self.label = model, label
        self.packet_samples, self.warmup = packet_samples, warmup
        self.evaluator = RollingEvaluator()
        self.running = False
        self.reset()

    def reset(self, record=None, position=0):
        record = getattr(self, "record", 0) if record is None else int(record)
        position = int(position)
        if not 0 <= record < len(self.eeg) or not 0 <= position < self.eeg.shape[-1]:
            raise ValueError("Record or seek position outside prepared data")
        self.record, self.position = record, position
        self.state, self.samples_since_reset = None, 0
        self.generation = getattr(self, "generation", 0) + 1
        self.sequence = 0
        self.evaluator.reset()

    def advance(self):
        if self.position >= self.eeg.shape[-1]:
            self.running = False
            return None
        start = self.position
        stop = min(start + self.packet_samples, self.eeg.shape[-1])
        # Only this tensor reaches the inference boundary.
        chunk = self.eeg[self.record, :, start:stop].copy()
        tick = time.monotonic()
        with torch.inference_mode():
            cleaned, state = self.model.step(torch.from_numpy(chunk)[None], self.state)
        output = cleaned[0].detach().cpu().numpy()
        if output.shape != chunk.shape or not np.isfinite(output).all():
            raise ValueError("Student returned invalid waveform data")
        self.state = state
        compute_ms = (time.monotonic() - tick) * 1000
        previous_count = self.samples_since_reset
        self.samples_since_reset += stop - start
        self.position = stop
        score_start = max(0, self.warmup - previous_count)
        target = None if self.reference is None else self.reference[self.record, :, start:stop]
        if target is not None and score_start < output.shape[-1]:
            self.evaluator.update(output[:, score_start:], target[:, score_start:])
        self.sequence += 1
        return dict(
            type="packet",
            sequence=self.sequence,
            generation=self.generation,
            record=self.record,
            start=start,
            stop=stop,
            sample_rate=200,
            raw=chunk.tolist(),
            cleaned=output.tolist(),
            reference=None if target is None else target.tolist(),
            warmup_remaining=max(0, self.warmup - self.samples_since_reset),
            compute_ms=compute_ms,
            metrics=self.evaluator.metrics(),
            label=self.label,
            reference_available=target is not None,
            prepared_replay=True,
        )


PAGE = r"""<!doctype html><meta charset="utf-8"><title>EEG student replay</title>
<style>body{background:#10151d;color:#dce5ef;font:14px system-ui;margin:18px}button,input,select{margin:4px;padding:6px}canvas{background:#080c12;width:100%;height:1100px}#status{white-space:pre-wrap}table{border-collapse:collapse}td,th{padding:4px 12px;text-align:left;border-bottom:1px solid #334} .legend{color:#9db3cb}</style>
<h2>19-channel EEG-only student replay</h2>
<p id="runmode">Connecting to the selected run mode…</p>
<p>Prepared 200 Hz data, paced in 100 ms packets. Research evaluation; source amplitude units are preserved.</p>
<button onclick="send('start')">Start</button><button onclick="send('pause')">Pause</button><button onclick="reset()">Reset</button>
<label>Record <input id="record" type="number" min="0" value="0" style="width:60px"></label>
<label>Seek seconds <input id="seek" type="number" min="0" value="0" style="width:80px"></label><button onclick="seek()">Seek / change record</button>
<label><input id="truth" type="checkbox" checked>Show stored reference</label>
<p class="legend">Amber: contaminated EEG · Blue: student output · Grey: stored reference, evaluator/display only</p>
<div id="status">Connecting…</div><canvas id="traces" width="1600" height="1100"></canvas>
<h3>Rolling SNR (1024 scored samples)</h3><div id="metrics"></div>
<script>
let socket=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws');
let traces=null, names=[], last=null;const canvas=document.getElementById('traces'),ctx=canvas.getContext('2d');
function send(action,extra={}){if(socket.readyState===1)socket.send(JSON.stringify({action,...extra}));}
function reset(){traces=null;send('reset',{record:Number(document.getElementById('record').value)});}
function seek(){traces=null;send('seek',{record:Number(document.getElementById('record').value),position:Math.round(Number(document.getElementById('seek').value)*200)});}
function db(x){return x===null?'waiting':x==='infinity'?'∞':Number(x).toFixed(2);}
function draw(p){if(!traces)traces=Array.from({length:19},()=>[[],[],[]]);
 for(let c=0;c<19;c++)for(let k=0;k<3;k++){let v=[p.raw,p.cleaned,p.reference][k]; if(v)traces[c][k].push(...v[c]);traces[c][k]=traces[c][k].slice(-2000);}
 ctx.clearRect(0,0,canvas.width,canvas.height);let row=canvas.height/19;
 for(let c=0;c<19;c++){let amp=Math.max(1e-15,...traces[c].flat().map(Math.abs));ctx.fillStyle='#dce5ef';ctx.fillText(names[c]||c,8,row*(c+.5));
  for(let k=0;k<3;k++){if(k===2&&!document.getElementById('truth').checked)continue;ctx.beginPath();ctx.strokeStyle=['#efb35a','#56bbff','#81909c'][k];let arr=traces[c][k];for(let j=0;j<arr.length;j++){let x=65+j*(canvas.width-70)/2000,y=row*(c+.5)-arr[j]/amp*row*.42;j?ctx.lineTo(x,y):ctx.moveTo(x,y);}ctx.stroke();}}
}
socket.onmessage=e=>{let p=JSON.parse(e.data);if(p.type==='hello'){names=p.channels;document.getElementById('record').max=p.records-1;document.getElementById('runmode').textContent=p.label;document.getElementById('status').textContent=p.label+'; '+p.records+' prepared records';return;}
 if(p.type==='packet'){last=p;draw(p);let m=p.metrics;document.getElementById('status').textContent=p.label+'\nRecord '+p.record+'; t='+(p.stop/200).toFixed(2)+'s; warm-up remaining '+p.warmup_remaining+' samples; compute '+p.compute_ms.toFixed(1)+' ms\nPrevious render ACK upper bound '+(p.previous_render_bound_ms===null?'waiting':p.previous_render_bound_ms.toFixed(1)+' ms')+'; '+(p.backpressure?'BACKPRESSURE: replay is slower than wall time; no samples dropped':'paced replay');
 document.getElementById('metrics').innerHTML='<p>Pooled rolling: '+db(m.pooled_rolling_snr_db)+' dB; cumulative: '+db(m.pooled_cumulative_snr_db)+' dB</p><table><tr><th>Channel</th><th>Rolling SNR dB</th></tr>'+names.map((n,i)=>'<tr><td>'+n+'</td><td>'+db(m.rolling_snr_db[i])+'</td></tr>').join('')+'</table>';
 requestAnimationFrame(()=>requestAnimationFrame(()=>send('ack',{sequence:p.sequence,generation:p.generation})));return;}
 if(p.type==='reset'){traces=null;ctx.clearRect(0,0,canvas.width,canvas.height);document.getElementById('metrics').textContent='Evaluator reset';}
 if(p.type==='error'||p.type==='end')document.getElementById('status').textContent=p.message;};
socket.onclose=()=>document.getElementById('status').textContent='Disconnected';
</script>"""


def create_app(data_path, checkpoint=None, *, identity=False, allow_unqualified=False):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse

    eeg, reference = load_arrays(data_path)
    model, label = load_student(checkpoint, identity=identity, allow_unqualified=allow_unqualified)
    app = FastAPI(title="EEG-only student research replay")

    @app.get("/")
    async def index():
        return HTMLResponse(PAGE)

    @app.websocket("/ws")
    async def websocket(websocket: WebSocket):
        await websocket.accept()
        replay = ReplaySession(eeg, reference, model, label)
        await websocket.send_json(
            dict(
                type="hello",
                channels=CHANNELS,
                records=len(eeg),
                label=label,
                prepared_sample_rate=200,
                reference_available=reference is not None,
            )
        )
        due, awaiting, first_release = time.monotonic() + 0.1, None, None
        previous_bound = None
        try:
            while True:
                now = time.monotonic()
                if replay.running and awaiting is None and now >= due:
                    # The earliest sample in a 100 ms acquisition packet is
                    # available one packet period before the packet is complete.
                    first_release = due - 0.1
                    packet = replay.advance()
                    if packet is None:
                        await websocket.send_json(
                            dict(type="end", message="End of prepared record")
                        )
                    else:
                        packet["previous_render_bound_ms"] = previous_bound
                        packet["backpressure"] = now - due > 0.1 or (
                            previous_bound is not None and previous_bound > 250
                        )
                        await websocket.send_json(packet)
                        awaiting = (packet["generation"], packet["sequence"])
                        due += 0.1
                timeout = (
                    0.05
                    if not replay.running or awaiting is not None
                    else max(0.001, min(0.05, due - time.monotonic()))
                )
                try:
                    command = await asyncio.wait_for(websocket.receive_json(), timeout=timeout)
                except asyncio.TimeoutError:
                    continue
                action = command.get("action")
                if action == "ack":
                    if (
                        awaiting is not None
                        and (command.get("generation"), command.get("sequence")) == awaiting
                    ):
                        previous_bound = (time.monotonic() - first_release) * 1000
                        awaiting = None
                elif action == "start":
                    replay.running = True
                    due = time.monotonic() + 0.1
                elif action == "pause":
                    replay.running = False
                elif action in ("reset", "seek"):
                    try:
                        replay.reset(
                            command.get("record"),
                            command.get("position", 0) if action == "seek" else 0,
                        )
                    except (ValueError, TypeError) as exc:
                        await websocket.send_json(dict(type="error", message=str(exc)))
                    else:
                        awaiting, previous_bound = None, None
                        due = time.monotonic() + 0.1
                        await websocket.send_json(dict(type="reset"))
                else:
                    await websocket.send_json(dict(type="error", message="Unknown control action"))
        except WebSocketDisconnect:
            pass
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            await websocket.send_json(dict(type="error", message=str(exc)))
            await websocket.close(code=1011)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--allow-unqualified", action="store_true")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--cpu-threads", default=2, type=int)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    import uvicorn

    uvicorn.run(
        create_app(
            args.data,
            args.checkpoint,
            identity=args.identity,
            allow_unqualified=args.allow_unqualified,
        ),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
