"""Field-trace checks for each training-side contact ablation."""
from ablate_getup_contact import VARIANTS, OUT, bundle, save
from calibrate_seated_field import dataset, simulate, FIT, CHECK

def main():
    fit, check = dataset(FIT), dataset(CHECK)
    results = {}
    for name, factors in VARIANTS.items():
        model = bundle(factors)
        metrics = {}
        for field, session in [("fit", fit), ("check", check)]:
            for mode in ("feedback", "command"):
                result = simulate(model["models"]["nominal"], model, session, kind=mode, rest_ms=1020)
                metrics[field + "_" + mode] = {k: result[k] for k in (
                    "pitch_rmse", "wheel_rmse", "gyro_rmse", "invalid", "initial_gaps", "early", "events")}
        results[name] = metrics
        save(OUT / "field_replay.json", results)
        print(name, {k: round(v["pitch_rmse"], 2) for k,v in metrics.items()}, flush=True)

if __name__ == "__main__":
    main()
