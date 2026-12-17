"""ENV.md 에 현재 실행 환경(패키지 버전, GPU, 장치)을 기록한다."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robocam.config import ROOT  # noqa: E402
from robocam.envinfo import write_markdown  # noqa: E402

write_markdown(ROOT / "ENV.md")
print((ROOT / "ENV.md").read_text())
