from pathlib import Path
import yaml

def main():
    cfg = yaml.safe_load(Path("config/phase2_lstm.yaml").read_text(encoding="utf-8"))
    print("Phase2 ready", cfg["model"]["n_features"])

if __name__ == "__main__":
    main()
