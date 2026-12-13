import sys

if __name__ == "__mp_main__":
    import importlib
    importlib.import_module("phaseb.native").module("cub200", "data")

from experiments.cub_followup.engine import fit, specification
from experiments.cub_followup.runtime import datasets, initial_student, reference, restore_payload
from experiments.cub_followup.storage import load_tensor_file

DATA_ROOT = "data/CUB_200_2011/CUB_200_2011"
PROJECT_ROOT = "outputs"
TEACHER_SHA = {
    "B70": "1cbbce981b80a78dd1a6636902693763973f2137850d58aa9e3ccb48b3560bf8",
    "B85": "83e567e79558217579b9586db60a844f2ba21a841879457dc8e428f124e7322e",
    "B90": "2ac3274d8dee799d1f5b6df8e1c30f126b053683fe22f7c14bf172e716a519e9",
}


def main(name, seed, stop_after_epoch):
    sets, _ = datasets(DATA_ROOT)
    teacher_ref = {"file": "best.pt", "sha256": TEACHER_SHA[name]}
    teacher = restore_payload(load_tensor_file(f"outputs/teachers/{name}/best.pt", TEACHER_SHA[name]))
    student, initial = initial_student(seed, PROJECT_ROOT)
    contract = {"job": f"KD_{name}_{seed}", "gpu": "RTX 5070 Ti",
                "source": {"teacher": teacher_ref, "initial": initial}}
    result = fit(student, sets["train"], sets["val"], f"outputs/kd_local/{name}/seed_{seed}",
                 specification("kd", seed=seed), contract, reference()["student_spec"],
                 teacher=teacher, stop_after_epoch=stop_after_epoch)
    print(result["state"], result.get("validation"))


if __name__ == "__main__":
    stop = int(sys.argv[3]) if len(sys.argv) > 3 else None
    main(sys.argv[1], int(sys.argv[2]), stop)