"""统一加载 config.yaml，给其他模块 import 使用。"""
from pathlib import Path
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"

with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# 把相对路径解析成绝对路径
CONFIG["data_dir"] = str(_PROJECT_ROOT / CONFIG["data_dir"])
CONFIG["vectorstore_dir"] = str(_PROJECT_ROOT / CONFIG["vectorstore_dir"])
CONFIG["models_cache_dir"] = str(_PROJECT_ROOT / CONFIG["models_cache_dir"])

# 确保目录存在
for k in ("data_dir", "vectorstore_dir", "models_cache_dir"):
    Path(CONFIG[k]).mkdir(parents=True, exist_ok=True)
