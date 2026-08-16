import subprocess
from pathlib import Path

def test_style_lint():
    root_dir = Path(__file__).parent.parent
    script_path = root_dir / "scripts" / "style_lint.py"
    
    result = subprocess.run(
        ["python", str(script_path)],
        cwd=str(root_dir),
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0, f"Style lint failed:\n{result.stdout}\n{result.stderr}"
