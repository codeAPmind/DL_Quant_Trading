from pathlib import Path
import yaml

def main():
    cfg = yaml.safe_load(Path("config/phase4_hk.yaml").read_text(encoding="utf-8"))
    print("Phase4 ready", cfg["futu"]["host"])

if __name__ == "__main__":
    main()
