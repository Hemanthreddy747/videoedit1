# NOTICE — third-party tools

shortsmith is a thin orchestrator. It ships **no** upstream source code; it calls
these projects as external programs or optional Python modules. Each remains under
its own license, held by its own authors.

| Project | Role in shortsmith | License | Link |
| --- | --- | --- | --- |
| **FFmpeg** | stitch, reframe, burn captions, mix, loudness, cover | LGPL-2.1+ / GPL-2+ (build-dependent) | https://ffmpeg.org |
| **auto-editor** (WyattBlue) | dead-air removal; we parse its `--export edl` | Unlicense | https://github.com/WyattBlue/auto-editor |
| **edge-tts** (rany2) | default neural text-to-speech | GPL-3.0 | https://github.com/rany2/edge-tts |
| **faster-whisper** (SYSTRAN) | optional word-level transcript / captions | MIT | https://github.com/SYSTRAN/faster-whisper |
| **PySceneDetect** (Breakthrough) | optional shot-boundary detection | BSD-3-Clause | https://github.com/Breakthrough/PySceneDetect |
| **AI-Youtube-Shorts-Generator** (Anil-matcha) | optional long-video → highlight clips | MIT | https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator |

## Notes on licensing

- **edge-tts is GPL-3.0.** shortsmith invokes it as a separate command-line
  program (`edge-tts ...`) and never imports or links its code, so shortsmith
  itself can stay MIT. If you vendor or import edge-tts into your own product,
  your distribution may become subject to the GPL.
- **FFmpeg** builds vary. If your ffmpeg is a GPL build (the common `gyan.dev`
  Windows build is), your *use* of it is fine, but redistributing that binary
  carries GPL obligations. ship instructions, not the binary.
- **auto-editor** is Unlicense (public domain) — no obligations.
- **PySceneDetect** (BSD-3) and **faster-whisper** (MIT) are permissive; retain
  their notices if you redistribute them.
- The **TTS fallbacks** (`Windows SAPI` via PowerShell, macOS `say`) are part of
  the operating system, not bundled here.

## Trademarks

YouTube and YouTube Shorts are trademarks of Google LLC. This project is not
affiliated with or endorsed by Google.
