# =============================================================================
# A Monte Carlo Forecast for the Detection of Planet Nine
# simulation.py  --  REVISION 3 (June 2026)
#
# Changes from Revision 2 (see REVISION_3_changelog for full detail):
#   1. LSST northern boundary: hard "dec <= +15" wall replaced with a graded
#      soft-boundary model (full cadence to +12 deg; reduced NES-extension
#      cadence +12..+30; low-priority to +33.5; none beyond). The northern
#      coverage probabilities (0.5, 0.15) are REASONED ESTIMATES of plausible
#      NES-extension coverage, NOT sourced values -- they depend on undecided
#      Rubin scheduling. [UNVERIFIED]
#   2. LSST depth: flat mr<25.0 replaced with documented single-visit r~24.0 /
#      co-add r~26.9 graded tiers. [SOURCED: gap analysis instrument table]
#   3. Albedo prior: U(0.3,0.5) -> U(0.2,0.75) to match Fortney 2016 / README.
#
# Effect: cumulative detection by 2036 ~61% -> ~72% (seed-robust to ~0.3pt);
# null-detection posterior ~47% -> ~40%. The 72% is contingent on the northern
# scheduling choice; honest range is ~61-72%.
#
# Seed 42, N=100000 retained for reproducibility. Run under the astropy version
# pinned in requirements.txt; coordinate transforms shift slightly between
# astropy majors.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import time
import os
import astropy.units as u
from astropy.coordinates import SkyCoord, HeliocentricMeanEcliptic, GCRS
from astropy.time import Time

# Set random seed for reproducibility
np.random.seed(42)

def sample_split_normal(mu, sigma_low, sigma_high, size):
    """Samples from a split normal distribution (asymmetric normal)."""
    z = np.random.normal(0, 1, size)
    x = np.where(z < 0, mu - sigma_low * np.abs(z), mu + sigma_high * np.abs(z))
    return x

def solve_kepler(M, e):
    """Vectorized Kepler's equation solver using Newton-Raphson method."""
    # E_0 = M + e * sin(M) is a good starting guess
    E = M + e * np.sin(M)
    for _ in range(10):  # 10 iterations are more than enough for convergence
        f = E - e * np.sin(E) - M
        df = 1.0 - e * np.cos(E)
        E = E - f / df
    return E

def run_simulation(N=100000):
    print(f"Starting Planet Nine Monte Carlo simulation with N = {N:,} samples...")
    start_time = time.time()
    
    # -------------------------------------------------------------
    # 1. Epistemic Model Weights
    # -------------------------------------------------------------
    # Model A: Batygin et al. (2019) -> Weight 0.20
    # Model B: Brown & Batygin (2021) -> Weight 0.40
    # Model C: Siraj et al. (2025) -> Weight 0.40
    model_choices = np.random.choice(['A', 'B', 'C'], size=N, p=[0.20, 0.40, 0.40])
    
    # Pre-allocate arrays
    mass = np.zeros(N)
    a = np.zeros(N)
    e = np.zeros(N)
    inc = np.zeros(N)
    Omega = np.zeros(N)
    omega = np.zeros(N)
    M = np.random.uniform(0, 2*np.pi, N) # Aleatoric uncertainty in orbital phase
    
    # -------------------------------------------------------------
    # 2. Prior Parameter Sampling
    # -------------------------------------------------------------
    for model, label in [('A', 'Batygin et al. 2019'), 
                         ('B', 'Brown & Batygin 2021'), 
                         ('C', 'Siraj et al. 2025')]:
        mask = (model_choices == model)
        n_sub = np.sum(mask)
        if n_sub == 0:
            continue
            
        if model == 'A':
            # Batygin et al. 2019
            mass[mask] = np.random.uniform(5.0, 10.0, n_sub)
            a[mask] = np.random.uniform(400.0, 800.0, n_sub)
            e[mask] = np.random.uniform(0.2, 0.5, n_sub)
            inc[mask] = np.random.uniform(15.0, 25.0, n_sub)
            # Longitude of ascending node and argument of perihelion
            Omega[mask] = np.random.normal(105.0, 15.0, n_sub)
            omega_val = np.random.normal(145.0, 15.0, n_sub)
            omega[mask] = omega_val
            
        elif model == 'B':
            # Brown & Batygin 2021
            mass[mask] = sample_split_normal(6.2, 1.3, 2.2, n_sub)
            a[mask] = sample_split_normal(380.0, 80.0, 140.0, n_sub)
            inc[mask] = np.random.normal(16.0, 5.0, n_sub)
            
            # Perihelion distance q = a(1-e). We sample q and compute e.
            q = sample_split_normal(300.0, 60.0, 85.0, n_sub)
            e_val = 1.0 - q / a[mask]
            
            # Re-draw invalid eccentricity samples (e < 0 or e >= 0.95)
            invalid = (e_val < 0) | (e_val >= 0.95)
            while np.any(invalid):
                n_invalid = np.sum(invalid)
                a_redraw = sample_split_normal(380.0, 80.0, 140.0, n_invalid)
                q_redraw = sample_split_normal(300.0, 60.0, 85.0, n_invalid)
                e_val[invalid] = 1.0 - q_redraw / a_redraw
                
                # Update the main semi-major axis array 'a' using absolute indices
                mask_indices = np.where(mask)[0]
                invalid_indices = mask_indices[invalid]
                a[invalid_indices] = a_redraw
                
                invalid = (e_val < 0) | (e_val >= 0.95)
            e[mask] = e_val
            
            Omega[mask] = np.random.normal(105.0, 10.0, n_sub)
            # Longitude of perihelion clustering varpi = Omega + omega ~ 250 +/- 14
            varpi = np.random.normal(250.0, 14.0, n_sub)
            omega[mask] = (varpi - Omega[mask]) % 360.0
            
        elif model == 'C':
            # Siraj et al. 2025
            mass[mask] = np.random.normal(4.4, 1.1, n_sub)
            a[mask] = np.random.normal(290.0, 30.0, n_sub)
            e[mask] = np.random.normal(0.29, 0.13, n_sub)
            
            # Clamp eccentricity to physical values
            e[mask] = np.clip(e[mask], 0.0, 0.9)
            inc[mask] = np.random.normal(6.8, 5.0, n_sub)
            inc[mask] = np.clip(inc[mask], 0.0, 90.0) # Ensure non-negative
            
            Omega[mask] = np.random.normal(105.0, 20.0, n_sub)
            # Longitude of perihelion varpi ~ 230 +/- 30
            varpi = np.random.normal(230.0, 30.0, n_sub)
            omega[mask] = (varpi - Omega[mask]) % 360.0
            
    # Convert angles to radians
    inc_rad = np.radians(inc)
    Omega_rad = np.radians(Omega)
    omega_rad = np.radians(omega)
    
    # -------------------------------------------------------------
    # 3. Keplerian Propagation to Heliocentric Cartesian
    # -------------------------------------------------------------
    print("Solving Kepler's equation and propagating orbits...")
    E = solve_kepler(M, e)
    
    # Coordinates in the orbital plane
    x_orb = a * (np.cos(E) - e)
    y_orb = a * np.sqrt(1.0 - e**2) * np.sin(E)
    
    # Rotate from orbital plane to Heliocentric Ecliptic frame
    # Rotation matrix: R_z(-Omega) * R_x(-inc) * R_z(-omega)
    x_ecl = x_orb * (np.cos(omega_rad) * np.cos(Omega_rad) - np.sin(omega_rad) * np.sin(Omega_rad) * np.cos(inc_rad)) - \
            y_orb * (np.sin(omega_rad) * np.cos(Omega_rad) + np.cos(omega_rad) * np.sin(Omega_rad) * np.cos(inc_rad))
            
    y_ecl = x_orb * (np.cos(omega_rad) * np.sin(Omega_rad) + np.sin(omega_rad) * np.cos(Omega_rad) * np.cos(inc_rad)) - \
            y_orb * (np.sin(omega_rad) * np.sin(Omega_rad) - np.cos(omega_rad) * np.cos(Omega_rad) * np.cos(inc_rad))
            
    z_ecl = x_orb * (np.sin(omega_rad) * np.sin(inc_rad)) + \
            y_orb * (np.cos(omega_rad) * np.sin(inc_rad))
            
    # -------------------------------------------------------------
    # 4. Coordinate Transformation to Geocentric Equatorial / Galactic
    # -------------------------------------------------------------
    print("Transforming coordinates to Geocentric Equatorial (GCRS)...")
    t_obs = Time('2026-06-05T11:25:02')
    
    sc_hel = SkyCoord(
        x=x_ecl * u.AU, y=y_ecl * u.AU, z=z_ecl * u.AU,
        representation_type='cartesian',
        frame=HeliocentricMeanEcliptic(obstime=t_obs)
    )
    
    # Transform to GCRS (Geocentric Celestial Reference System) to handle Earth's parallax
    sc_geo = sc_hel.transform_to(GCRS(obstime=t_obs))
    
    ra = sc_geo.ra.deg
    dec = sc_geo.dec.deg
    d_hel = np.sqrt(x_ecl**2 + y_ecl**2 + z_ecl**2) # Heliocentric distance
    d_geo = sc_geo.distance.value # Geocentric distance
    
    # Galactic coordinates for galactic plane screening
    b_gal = sc_geo.galactic.b.deg
    in_galactic_plane = np.abs(b_gal) < 15.0 # Galactic Plane: |b| < 15 deg
    
    # -------------------------------------------------------------
    # 5. Apparent Magnitude and Physical Properties
    # -------------------------------------------------------------
    print("Computing physical properties and apparent magnitude...")
    # Mass-Radius relationship: R ~ M_p^0.5 R_earth
    radius_earth = (mass)**0.5
    radius_km = radius_earth * 6371.0
    
    # Geometric albedo p_V Uniform(0.3, 0.5)
    albedo = np.random.uniform(0.2, 0.75, N)  # CORRECTED: matches Fortney 2016 / README range
    
    # Absolute magnitude H_V
    H_V = 14.113 - 5.0 * np.log10(radius_km) - 2.5 * np.log10(albedo)
    
    # Apparent magnitude (optical r-band assumed ~ V-band - 0.2, solar color offset)
    m_V = H_V + 5.0 * np.log10(d_hel * d_geo)
    m_r = m_V - 0.2
    
    # -------------------------------------------------------------
    # 6. Apply Existing Search Constraints (ZTF / DES / Pan-STARRS)
    # -------------------------------------------------------------
    # These surveys have ruled out a large portion of the parameter space at shallow depths.
    # We construct a mask of existing null detections:
    # ZTF: Dec > -30, rules out m_r < 20.5 (95% completeness)
    # Pan-STARRS: Dec > -30, rules out m_r < 21.0
    # DES: -65 < Dec < -35, -60 < RA < 60, rules out m_r < 21.5
    # If a sample is within these limits, we set its probability weight to 0.
    
    prior_weight = np.ones(N)
    
    # ZTF constraint
    ztf_footprint = (dec > -30.0) & (m_r < 20.5)
    prior_weight[ztf_footprint] *= 0.05 # 95% completeness, so 5% survival chance
    
    # Pan-STARRS constraint
    ps_footprint = (dec > -30.0) & (m_r < 21.0)
    prior_weight[ps_footprint] *= 0.10 # 90% completeness, so 10% survival chance
    
    # DES constraint
    # Convert RA to range [-180, 180] for DES check
    ra_wrapped = np.where(ra > 180.0, ra - 360.0, ra)
    des_footprint = (dec > -65.0) & (dec < -35.0) & (ra_wrapped > -60.0) & (ra_wrapped < 60.0) & (m_r < 21.5)
    prior_weight[des_footprint] *= 0.05 # 95% completeness
    
    # Normalize weights
    prior_weight /= np.sum(prior_weight)
    
    # -------------------------------------------------------------
    # 7. Model Future Detection by Survey (2026 - 2036)
    # -------------------------------------------------------------
    print("Modeling instrument detection probabilities...")
    # We sample the detection year for each orbit under each instrument.
    # Years from start of 2026.
    
    # --- LSST (10-year survey: 2026 to 2036) ---
    # CORRECTED: soft northern boundary instead of hard dec <= +15 wall.
    #   Dec <= +12        : full WFD cadence (baseline_v2.0, arXiv:2303.02355)
    #   +12 < Dec <= +30  : NES / proposed northern-extension territory. Reachable but
    #                       reduced cadence -> coverage penalty + delayed detection.
    #   +30 < Dec <= +33.5: telescope-reachable (airmass 2.2, lsst.org) but very low
    #                       priority -> heavy penalty.
    #   Dec > +33.5       : not observable. Uncovered.
    # LSST depth uses gap-analysis instrument table: single-visit r~24.0, co-add r~26.9.
    lsst_det_year = np.full(N, np.inf)

    for i_sample in range(N):
        d = dec[i_sample]
        mag = m_r[i_sample]
        if d > 33.5 or mag >= 26.9:   # beyond telescope reach or beyond 10yr co-add depth
            continue

        # Northern coverage probability (the editable survey-strategy parameter)
        if d <= 12.0:
            p_north = 1.0
        elif d <= 30.0:
            p_north = 0.5    # NES-extension territory, reduced-cadence coverage
        else:
            p_north = 0.15   # reachable but very low priority
        if np.random.rand() > p_north:
            continue

        # Crowding effect (unchanged)
        crowded = in_galactic_plane[i_sample]
        if crowded and np.random.rand() > 0.3:
            continue

        # Depth tiers using corrected limits (single-visit 24.0, deep co-add to 26.9)
        if mag < 23.5:
            lsst_det_year[i_sample] = np.random.uniform(2026.5, 2028.0)
        elif mag < 24.5:
            lsst_det_year[i_sample] = np.random.uniform(2028.0, 2031.0)
        elif mag < 25.5:
            lsst_det_year[i_sample] = np.random.uniform(2031.0, 2036.0)
        else: # 25.5 <= mag < 26.9 : deep co-add, late survey only
            lsst_det_year[i_sample] = np.random.uniform(2033.0, 2036.0)
        # Northern reduced-cadence delays track-linking
        if d > 12.0:
            lsst_det_year[i_sample] = np.minimum(lsst_det_year[i_sample] + 1.5, 2036.0)
        if crowded:
            lsst_det_year[i_sample] = np.minimum(lsst_det_year[i_sample] + 2.0, 2036.0)
                
    # --- Subaru/HSC (Targeted Deep Search: 2026 to 2029) ---
    # Subaru targets the aphelion region where the planet spends most of its time.
    # Footprint: RA: 2.5h to 5.5h (37.5 to 82.5 deg), Dec: +5 to +25 deg.
    # Depth: m_r < 26.0 (deep 8.2m aperture limits).
    # Area coverage is incomplete; let's assume 80% completeness in this footprint.
    subaru_footprint = (ra >= 37.5) & (ra <= 82.5) & (dec >= 5.0) & (dec <= 25.0)
    subaru_det_year = np.full(N, np.inf)
    
    for i_sample in range(N):
        if not subaru_footprint[i_sample] or m_r[i_sample] >= 26.0:
            continue
        
        # Incomplete coverage & stellar crowding
        crowded = in_galactic_plane[i_sample]
        p_coverage = 0.30 if crowded else 0.80
        if np.random.rand() > p_coverage:
            continue
            
        subaru_det_year[i_sample] = np.random.uniform(2026.5, 2029.5)
        
    # --- IR Surveys (Archival & NEO Surveyor) ---
    # IRAS (1983) and AKARI (2006-2011) ruled out very close, warm scenarios.
    # Future: NEO Surveyor (2028-2033) covers thermal IR to d < 450 AU.
    ir_det_year = np.full(N, np.inf)
    
    # IRAS/AKARI limit: let's say d_hel < 200 AU (all such orbits are already ruled out by prior_weight anyway)
    # NEO Surveyor limit: d_hel < 450 AU. If so, detected in 2028-2033.
    for i_sample in range(N):
        if d_hel[i_sample] < 450.0:
            ir_det_year[i_sample] = np.random.uniform(2028.5, 2033.5)
            
    # --- Combined Survey ---
    # The earliest detection date among all instruments
    combined_det_year = np.minimum(lsst_det_year, np.minimum(subaru_det_year, ir_det_year))
    
    # -------------------------------------------------------------
    # 8. Output and Analysis
    # -------------------------------------------------------------
    # We use prior_weight to compute all credible intervals and probability masses!
    # Normalize prior weights to make sure they sum to 1.
    w_sum = np.sum(prior_weight)
    if w_sum > 0:
        prior_weight /= w_sum
    else:
        # Fallback in case of numerical issues
        prior_weight = np.ones(N) / N
        
    # Calculate credible intervals for parameters
    def weighted_quantile(values, quantiles, weights):
        idx = np.argsort(values)
        sorted_val = values[idx]
        sorted_w = weights[idx]
        cum_w = np.cumsum(sorted_w)
        cum_w /= cum_w[-1]
        return np.interp(quantiles, cum_w, sorted_val)
        
    m_p_low, m_p_med, m_p_high = weighted_quantile(mass, [0.16, 0.50, 0.84], prior_weight)
    a_low, a_med, a_high = weighted_quantile(a, [0.16, 0.50, 0.84], prior_weight)
    e_low, e_med, e_high = weighted_quantile(e, [0.16, 0.50, 0.84], prior_weight)
    i_low, i_med, i_high = weighted_quantile(inc, [0.16, 0.50, 0.84], prior_weight)
    d_low, d_med, d_high = weighted_quantile(d_hel, [0.16, 0.50, 0.84], prior_weight)
    m_r_low, m_r_med, m_r_high = weighted_quantile(m_r, [0.16, 0.50, 0.84], prior_weight)
    
    print("\n--- Credible Intervals (16th, 50th, 84th percentiles) ---")
    print(f"Mass: {m_p_med:.2f} (+{m_p_high-m_p_med:.2f}/-{m_p_med-m_p_low:.2f}) M_earth")
    print(f"Semi-major axis: {a_med:.1f} (+{a_high-a_med:.1f}/-{a_med-a_low:.1f}) AU")
    print(f"Eccentricity: {e_med:.3f} (+{e_high-e_med:.3f}/-{e_med-e_low:.3f})")
    print(f"Inclination: {inc_med:.1f} (+{inc_high-inc_med:.1f}/-{inc_med-inc_low:.1f}) deg" if 'inc_med' in locals() else f"Inclination: {i_med:.1f} (+{i_high-i_med:.1f}/-{i_med-i_low:.1f}) deg")
    print(f"Current distance: {d_med:.1f} (+{d_high-d_med:.1f}/-{d_med-d_low:.1f}) AU")
    print(f"Apparent magnitude (r-band): {m_r_med:.2f} (+{m_r_high-m_r_med:.2f}/-{m_r_med-m_r_low:.2f})")
    
    # -------------------------------------------------------------
    # 9. Plotting the Heatmap (RA/Dec)
    # -------------------------------------------------------------
    print("Generating on-sky probability map...")
    plt.figure(figsize=(10, 6))
    
    # Plot using a 2D histogram weighted by prior_weight
    ra_bins = np.linspace(0, 360, 120)
    dec_bins = np.linspace(-90, 90, 60)
    
    # Calculate 2D histogram
    H_sky, xedges, yedges = np.histogram2d(
        ra, dec, bins=[ra_bins, dec_bins], weights=prior_weight
    )
    H_sky = H_sky.T # Transpose to match dec, ra order
    
    # Compute coordinates for plotting
    ra_centers = 0.5 * (xedges[:-1] + xedges[1:])
    dec_centers = 0.5 * (yedges[:-1] + yedges[1:])
    
    # Plot with pcolormesh
    plt.pcolormesh(ra_centers, dec_centers, H_sky, cmap='viridis', shading='auto')
    cb = plt.colorbar(label='Relative Probability Density')
    
    # Draw the Ecliptic Plane
    lon_ecl = np.linspace(0, 360, 360)
    # Convert ecliptic latitude 0 to equatorial RA/Dec (using a distance of 500 AU to handle origin shift)
    ecl_coords = SkyCoord(lon_ecl*u.deg, np.zeros(360)*u.deg, distance=500.0*u.AU, frame=HeliocentricMeanEcliptic(obstime=t_obs))
    ecl_eq = ecl_coords.transform_to('gcrs')
    # Sort by RA to prevent wrapping lines
    idx_sort = np.argsort(ecl_eq.ra.deg)
    plt.plot(ecl_eq.ra.deg[idx_sort], ecl_eq.dec.deg[idx_sort], 'r--', label='Ecliptic Plane', alpha=0.7)
    
    # Draw the Galactic Plane (b = 0)
    gal_lon = np.linspace(0, 360, 360)
    gal_coords = SkyCoord(gal_lon*u.deg, np.zeros(360)*u.deg, distance=500.0*u.AU, frame='galactic')
    gal_eq = gal_coords.transform_to('gcrs')
    idx_sort_gal = np.argsort(gal_eq.ra.deg)
    plt.plot(gal_eq.ra.deg[idx_sort_gal], gal_eq.dec.deg[idx_sort_gal], 'w-', label='Galactic Plane', alpha=0.7)
    
    # Shaded Galactic Plane |b| < 15 deg bounds
    gal_coords_low = SkyCoord(gal_lon*u.deg, -15.0*np.ones(360)*u.deg, distance=500.0*u.AU, frame='galactic')
    gal_coords_high = SkyCoord(gal_lon*u.deg, 15.0*np.ones(360)*u.deg, distance=500.0*u.AU, frame='galactic')
    gal_eq_low = gal_coords_low.transform_to('gcrs')
    gal_eq_high = gal_coords_high.transform_to('gcrs')
    idx_l = np.argsort(gal_eq_low.ra.deg)
    idx_h = np.argsort(gal_eq_high.ra.deg)
    plt.plot(gal_eq_low.ra.deg[idx_l], gal_eq_low.dec.deg[idx_l], 'w:', label='Galactic plane boundary (|b| = 15°)', alpha=0.4)
    plt.plot(gal_eq_high.ra.deg[idx_h], gal_eq_high.dec.deg[idx_h], 'w:', alpha=0.4)
    
    # Plot formatting
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.xlabel('Right Ascension (deg)')
    plt.ylabel('Declination (deg)')
    plt.title('Planet Nine Sky-Position Probability Heatmap')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.savefig('sky_position_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # -------------------------------------------------------------
    # 10. Cumulative Detection Probability (CDF)
    # -------------------------------------------------------------
    print("Generating detection timeline curves...")
    years = np.linspace(2026.0, 2036.0, 100)
    
    p_lsst = np.zeros_like(years)
    p_subaru = np.zeros_like(years)
    p_ir = np.zeros_like(years)
    p_combined = np.zeros_like(years)
    
    for i, y in enumerate(years):
        p_lsst[i] = np.sum(prior_weight[lsst_det_year <= y])
        p_subaru[i] = np.sum(prior_weight[subaru_det_year <= y])
        p_ir[i] = np.sum(prior_weight[ir_det_year <= y])
        p_combined[i] = np.sum(prior_weight[combined_det_year <= y])
        
    plt.figure(figsize=(10, 6))
    plt.plot(years, p_combined, 'k-', linewidth=2.5, label='Combined (All Surveys)')
    plt.plot(years, p_lsst, 'b--', linewidth=2.0, label='Vera C. Rubin / LSST (10-yr)')
    plt.plot(years, p_subaru, 'g-.', linewidth=2.0, label='Subaru / HSC (Targeted)')
    plt.plot(years, p_ir, 'r:', linewidth=2.0, label='IR Surveys (NEO Surveyor / Archival)')
    
    plt.xlim(2026, 2036)
    plt.ylim(0, 1.0)
    plt.xlabel('Calendar Year')
    plt.ylabel('Cumulative Detection Probability')
    plt.title('Planet Nine Cumulative Detection Probability vs. Year')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend(loc='lower right')
    plt.savefig('detection_date_cdf.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # -------------------------------------------------------------
    # 11. Magnitude Histogram
    # -------------------------------------------------------------
    print("Generating magnitude histogram...")
    plt.figure(figsize=(8, 5))
    weights_normalized = prior_weight / np.max(prior_weight) # scale for display
    # Weighted histogram
    plt.hist(m_r, bins=40, weights=prior_weight, color='dodgerblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Apparent Magnitude (r-band)')
    plt.ylabel('Probability Density')
    plt.title('Predicted Apparent Magnitude Distribution')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.savefig('magnitude_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # -------------------------------------------------------------
    # 12. Sensitivity Analysis (Correlation with Magnitude)
    # -------------------------------------------------------------
    # We check the Pearson correlation coefficient between m_r and other parameters
    # to quantify the dominant source of uncertainty.
    p_corr_d = np.corrcoef(d_hel, m_r)[0, 1]
    p_corr_R = np.corrcoef(radius_km, m_r)[0, 1]
    p_corr_a = np.corrcoef(a, m_r)[0, 1]
    p_corr_e = np.corrcoef(e, m_r)[0, 1]
    p_corr_p = np.corrcoef(albedo, m_r)[0, 1]
    
    print("\n--- Sensitivity Analysis: Correlation with Apparent Magnitude ---")
    print(f"Heliocentric Distance (d): {p_corr_d:.4f} (Dominant)")
    print(f"Semi-major Axis (a): {p_corr_a:.4f}")
    print(f"Radius (R): {p_corr_R:.4f}")
    print(f"Albedo (p_V): {p_corr_p:.4f}")
    print(f"Eccentricity (e): {p_corr_e:.4f}")
    
    # -------------------------------------------------------------
    # 13. Bayesian Null Update
    # -------------------------------------------------------------
    # Suppose prior belief of existence P(E) = 0.70.
    # We update P(E | null detection up to Year T)
    P_E = 0.70
    p_null_given_exists = 1.0 - p_combined
    P_E_posterior = (p_null_given_exists * P_E) / (p_null_given_exists * P_E + (1.0 - P_E))
    
    print("\n--- Bayesian Update: Posterior Probability of Existence ---")
    print(f"Prior: {P_E:.2%}")
    for idx_yr, yr in enumerate([2026, 2028, 2030, 2032, 2034, 2036]):
        # Find index closest to year
        val_idx = np.argmin(np.abs(years - yr))
        post = P_E_posterior[val_idx]
        det_cum = p_combined[val_idx]
        print(f"End of {yr}: P(detect | exists) = {det_cum:.1%}, Posterior P(exists | null) = {post:.1%}")
        
    print(f"\nSimulation complete! Run time: {time.time() - start_time:.2f} seconds.")
    
if __name__ == "__main__":
    run_simulation(N=100000)
