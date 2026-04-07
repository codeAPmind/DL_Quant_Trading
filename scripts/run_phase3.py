from pathlib import Path
import yaml

def main():
    cfg = yaml.safe_load(Path("config/phase3_rl.yaml").read_text(encoding="utf-8"))
    print("Phase3 ready", cfg["agent"]["algorithm"])

if __name__ == "__main__":
    main()
