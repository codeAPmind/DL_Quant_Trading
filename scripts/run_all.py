import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="all")
    args = p.parse_args()
    phases = ["1", "2", "3", "4"] if args.phase == "all" else args.phase.split(",")
    for ph in phases:
        if ph == "1":
            from scripts.run_phase1 import main as m1; m1()
        if ph == "2":
            from scripts.run_phase2 import main as m2; m2()
        if ph == "3":
            from scripts.run_phase3 import main as m3; m3()
        if ph == "4":
            from scripts.run_phase4 import main as m4; m4()
    print("Pipeline complete")

if __name__ == "__main__":
    main()
