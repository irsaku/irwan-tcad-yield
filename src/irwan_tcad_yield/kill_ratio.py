"""
Kill ratio yield model for SiC power devices.
Based on Baierhofer et al. (2023): KR ≈ 0.72 for EA-TDs in SBDs/MOSFETs.
"""
import numpy as np

def kill_ratio_yield(n_devices: int, ea_td_density: float, device_area_cm2: float,
                     kr: float = 0.72) -> dict:
    """
    Estimate device yield from EA-TD density.
    Args:
        n_devices: number of devices on wafer
        ea_td_density: EA-TD density in cm^-2
        device_area_cm2: active device area in cm^2
        kr: kill ratio (default 0.72 from Baierhofer et al. 2023)
    Returns:
        dict: yield_pct, n_fail, n_pass, mean_ea_td_per_device
    """
    mean_defects = ea_td_density * device_area_cm2
    # Poisson distributed EA-TDs per device
    n_defects_per_device = np.random.poisson(mean_defects, size=n_devices)
    p_fail_per_device = 1 - (1 - kr) ** n_defects_per_device
    fail_mask = np.random.uniform(0, 1, n_devices) < p_fail_per_device
    n_fail = int(fail_mask.sum())
    n_pass = n_devices - n_fail
    return {"yield_pct": n_pass/n_devices*100, "n_fail": n_fail, "n_pass": n_pass,
            "mean_ea_td_per_device": float(mean_defects), "kr_used": kr}

def scan_ea_td_impact(ea_td_range=(1e3, 1e6), n_points=50, n_devices=1000,
                      device_area_cm2=1e-3):
    """Sweep EA-TD density to get yield vs density curve."""
    densities = np.logspace(np.log10(ea_td_range[0]), np.log10(ea_td_range[1]), n_points)
    yields = [kill_ratio_yield(n_devices, d, device_area_cm2)["yield_pct"]
              for d in densities]
    return densities, np.array(yields)

if __name__ == "__main__":
    np.random.seed(42)
    # Example: 4H-SiC SBD wafer
    # EA-TD density: only ~4-7% of total TSD density (~300-500 cm^-2) = ~15-35 cm^-2
    ea_td_density = 20  # cm^-2 (realistic for optimized 4H-SiC wafer)
    device_area = 4e-3  # cm^2 (2mm x 2mm die)
    result = kill_ratio_yield(1000, ea_td_density, device_area, kr=0.72)
    print(f"EA-TD yield model (Baierhofer 2023 benchmark):")
    print(f"  EA-TD density: {ea_td_density} cm^-2")
    print(f"  Device area: {device_area*100:.0f} mm^2")
    print(f"  Mean EA-TDs/device: {result['mean_ea_td_per_device']:.3f}")
    print(f"  Yield: {result['yield_pct']:.1f}%")
    print(f"  Failed: {result['n_fail']}/1000")
