"""Capture an animated GIF preview directly from the Three.js 3D viewer.

Serves `docs/assets/mannequin_demo_3d.html` over an ephemeral local HTTP server,
drives headless Chromium via CDP + Node.js across a 4-turn carving window with a
3/4 front-side camera arc, and encodes a palette-optimized GIF via ffmpeg.

Output: docs/assets/mannequin_3d_preview.gif (no raw athlete identifiers or data).
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import tempfile
import textwrap
import threading

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"
DEMO_HTML = ASSETS_DIR / "mannequin_demo_3d.html"
OUT_GIF = ASSETS_DIR / "mannequin_3d_preview.gif"

CHROMIUM_BIN = "/snap/bin/chromium"


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _node_cdp_script() -> str:
    return textwrap.dedent(
        r"""
        import fs from "node:fs";
        import path from "node:path";

        const [cdpPort, pageUrl, outDir, nStr, t0Str, t1Str] = process.argv.slice(2);
        const N = parseInt(nStr, 10);
        const T0 = parseFloat(t0Str);
        const T1 = parseFloat(t1Str);

        async function sleep(ms) {
          return new Promise((r) => setTimeout(r, ms));
        }

        async function waitForPageTarget(port) {
          for (let k = 0; k < 60; k++) {
            try {
              const res = await fetch(`http://127.0.0.1:${port}/json/list`);
              if (res.ok) {
                const list = await res.json();
                const page = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
                if (page) return page.webSocketDebuggerUrl;
              }
            } catch (_) {}
            await sleep(250);
          }
          throw new Error("Timed out waiting for Chromium CDP target");
        }

        function createCdpClient(wsUrl) {
          return new Promise((resolve, reject) => {
            const ws = new WebSocket(wsUrl);
            let nextId = 1;
            const pending = new Map();

            ws.addEventListener("open", () => {
              resolve({
                send(method, params = {}) {
                  const id = nextId++;
                  return new Promise((res, rej) => {
                    pending.set(id, { res, rej });
                    ws.send(JSON.stringify({ id, method, params }));
                  });
                },
                close() {
                  ws.close();
                },
              });
            });

            ws.addEventListener("message", (evt) => {
              const msg = JSON.parse(evt.data.toString());
              if (msg.id && pending.has(msg.id)) {
                const { res, rej } = pending.get(msg.id);
                pending.delete(msg.id);
                if (msg.error) {
                  rej(new Error(`${msg.error.message} (${msg.error.code})`));
                } else {
                  res(msg.result || {});
                }
              }
            });

            ws.addEventListener("error", (err) => reject(err));
          });
        }

        async function evalJs(cdp, expression) {
          const out = await cdp.send("Runtime.evaluate", {
            expression,
            awaitPromise: true,
            returnByValue: true,
          });
          if (out.exceptionDetails) {
            throw new Error(`JS error: ${JSON.stringify(out.exceptionDetails)}`);
          }
          return out.result ? out.result.value : undefined;
        }

        (async () => {
          const wsUrl = await waitForPageTarget(cdpPort);
          const cdp = await createCdpClient(wsUrl);
          try {
            await cdp.send("Page.enable");
            await cdp.send("Runtime.enable");
            await cdp.send("Page.navigate", { url: pageUrl });

            let ready = false;
            for (let k = 0; k < 80; k++) {
              ready = await evalJs(
                cdp,
                "typeof clip !== 'undefined' && typeof updateMannequinPose === 'function' && typeof render2DChart === 'function' && typeof renderer !== 'undefined'"
              );
              if (ready) break;
              await sleep(200);
            }
            if (!ready) {
              throw new Error("Three.js visualizer did not finish initializing");
            }

            // Force Pro Athlete run, pause playback loop, and settle layout
            await evalJs(
              cdp,
              `(() => {
                if (typeof CLIPS !== 'undefined' && CLIPS['pro_sample_slalom_run']) {
                  switchClip('pro_sample_slalom_run');
                }
                isPlaying = false;
                const playBtn = document.getElementById('play-pause-btn');
                if (playBtn) playBtn.textContent = '▶';
                if (typeof controls !== 'undefined') controls.enableDamping = false;
                return new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))));
              })()`
            );

            for (let i = 0; i < N; i++) {
              const t = T0 + ((T1 - T0) * i) / Math.max(1, N - 1);
              await evalJs(
                cdp,
                `(() => {
                  const t = ${t.toFixed(4)};
                  currentTime = t;
                  updateMannequinPose(t);
                  const zCur = (typeof boardGroup !== 'undefined' && boardGroup) ? boardGroup.position.z : controls.target.z;
                  controls.target.set(2.4, 0.15, 0.35 * zCur);
                  camera.position.set(-3.4, 2.95, 0.55 * zCur - 0.55);
                  document.getElementById('timeline-slider').value = (t / clip.duration) * 1000;
                  document.getElementById('time-readout').textContent = t.toFixed(2) + ' / ' + clip.duration.toFixed(2) + ' s';
                  render2DChart();
                  controls.update();
                  renderer.render(scene, camera);
                  return new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))));
                })()`
              );
              const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
              const fpath = path.join(outDir, `frame_${String(i).padStart(4, "0")}.png`);
              fs.writeFileSync(fpath, Buffer.from(shot.data, "base64"));
            }
          } finally {
            cdp.close();
          }
        })().catch((err) => {
          console.error(err);
          process.exit(1);
        });
        """
    ).strip()


def capture_threejs_gif(
    *,
    n_frames: int = 88,
    fps: int = 12,
    t_start: float = 3.80,
    t_end: float = 11.80,
    sample_out: Path | None = None,
) -> Path:
    if not DEMO_HTML.exists():
        raise FileNotFoundError(
            f"Missing {DEMO_HTML}; run `scripts/build_mannequin_viewer.py --public-demo` first."
        )

    handler = partial(_QuietHandler, directory=str(ASSETS_DIR))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    http_port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    cdp_port = _find_free_port()

    try:
        with (
            tempfile.TemporaryDirectory(prefix="mannequin_frames_") as frames_dir,
            tempfile.TemporaryDirectory(prefix="chromium_profile_") as profile_dir,
        ):
            frames_path = Path(frames_dir)
            cdp_script_path = frames_path / "capture_cdp.mjs"
            cdp_script_path.write_text(_node_cdp_script(), encoding="utf-8")

            cmd_chrome = [
                CHROMIUM_BIN,
                "--headless",
                "--no-sandbox",
                "--disable-gpu-sandbox",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--window-size=1200,720",
                f"--user-data-dir={profile_dir}",
                f"--remote-debugging-port={cdp_port}",
                "about:blank",
            ]
            proc = subprocess.Popen(
                cmd_chrome,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                page_url = f"http://127.0.0.1:{http_port}/{DEMO_HTML.name}"
                print(f"Capturing {n_frames} Three.js frames from {page_url} ({t_start:.2f}s .. {t_end:.2f}s)...")
                subprocess.run(
                    [
                        "node",
                        str(cdp_script_path),
                        str(cdp_port),
                        page_url,
                        str(frames_path),
                        str(n_frames),
                        f"{t_start:.4f}",
                        f"{t_end:.4f}",
                    ],
                    check=True,
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

            if sample_out is not None:
                mid_frame = frames_path / f"frame_{n_frames // 3:04d}.png"
                sample_out.parent.mkdir(parents=True, exist_ok=True)
                sample_out.write_bytes(mid_frame.read_bytes())
                print(f"Saved sample PNG frame to: {sample_out}")

            OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
            vf_filter = (
                f"fps={fps},scale=960:-1:flags=lanczos,split[s0][s1];"
                "[s0]palettegen=max_colors=192:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(frames_path / "frame_%04d.png"),
                    "-vf",
                    vf_filter,
                    "-loop",
                    "0",
                    str(OUT_GIF),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )

        size_kb = OUT_GIF.stat().st_size / 1024.0
        print(f"Saved Three.js animated preview to: {OUT_GIF} ({size_kb:.1f} KB)")
        return OUT_GIF
    finally:
        httpd.shutdown()
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture animated Three.js preview GIF via headless Chromium.")
    parser.add_argument("--frames", type=int, default=88, help="Number of frames to capture (default: 88).")
    parser.add_argument("--fps", type=int, default=12, help="Output GIF framerate (default: 12).")
    parser.add_argument("--t-start", type=float, default=3.80, help="Start timestamp in seconds.")
    parser.add_argument("--t-end", type=float, default=11.80, help="End timestamp in seconds.")
    parser.add_argument("--sample-out", type=Path, default=None, help="Optional PNG path to save a preview frame.")
    args = parser.parse_args()

    capture_threejs_gif(
        n_frames=args.frames,
        fps=args.fps,
        t_start=args.t_start,
        t_end=args.t_end,
        sample_out=args.sample_out,
    )


if __name__ == "__main__":
    main()
