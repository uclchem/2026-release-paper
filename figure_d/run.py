"""
Run GAR (Grain-Assisted Recombination) comparison models.

This script compares UCLCHEM Cloud models with and without GAR by dynamically
disabling GAR reactions at runtime using the advanced RuntimeNetwork interface.
Three different cosmic ray ionization rates are tested (zeta = 1e0, 1e2, 1e4).
"""

import pickle
from pathlib import Path

import uclchem
from uclchem.advanced import RuntimeNetwork

# Output data to data/ subdirectory
data_dir = Path(__file__).parent / "data"
data_dir.mkdir(exist_ok=True)

# Define cosmic ray ionization rates to test
zeta_values = {
    "low": 1e0,
    "medium": 1e2,
    "high": 1e4,
}


if __name__ == "__main__":
    print("=" * 80)
    print("GAR COMPARISON STUDY")
    print("=" * 80)
    print("\nDynamically disabling GAR reactions using RuntimeNetwork interface")
    print(f"Output directory: {data_dir}")

    # Load the RuntimeNetwork to identify GAR reactions
    print("\n" + "=" * 80)
    print("Loading chemical network and identifying GAR reactions...")
    print("=" * 80)

    network = RuntimeNetwork()
    total_reactions = len(network.get_reaction_list())
    print(f"Total reactions in network: {total_reactions}")

    # Find all GAR reactions using the RuntimeNetwork API
    gar_reaction_indices = []
    gar_reactions_info = []

    for idx, reaction in network.get_reaction_dict().items():
        if reaction.get_reaction_type() == "GAR":
            gar_reaction_indices.append(idx)
            reactants = reaction.get_reactants()
            products = reaction.get_products()
            reaction_str = f"{reactants[0]} + GAR -> {products[0]}"
            gar_reactions_info.append((idx, reaction_str))

    print(f"\nFound {len(gar_reaction_indices)} GAR reactions:")
    for idx, rxn_str in gar_reactions_info:
        print(f"  Reaction {idx}: {rxn_str}")

    # Store results for both cases
    results_no_gar = {}
    results_with_gar = {}

    # ============================================================================
    # RUN MODELS WITHOUT GAR
    # ============================================================================
    print("\n" + "=" * 80)
    print("PART 1: Running models WITHOUT GAR (reactions disabled)")
    print("=" * 80)

    for zeta_label, zeta_value in zeta_values.items():
        print(f"\n{'=' * 80}")
        print(f"Running NO-GAR model with zeta = {zeta_value:.0e}")
        print(f"{'=' * 80}")

        # Reset network to initial state
        network.reset_to_initial_state()

        # Disable all GAR reactions
        for idx in gar_reaction_indices:
            network.disable_reaction(idx)

        print(f"Disabled {len(gar_reaction_indices)} GAR reactions")

        # Set up parameter dictionary for Cloud model
        param_dict = {
            "endAtFinalDensity": False,  # stop at finalTime
            "freefall": False,  # don't increase density
            "initialDens": 1e4,  # starting density (cm^-3)
            "initialTemp": 10.0,  # temperature of gas (K)
            "finalTime": 1e6,  # final time (years)
            "rout": 0.1,  # radius of cloud in pc
            "baseAv": 10.0,  # visual extinction at cloud edge (high Av for dark cloud)
            "zeta": zeta_value,  # cosmic ray ionization rate
            "enforceChargeConservation": True,  # enforce charge conservation
            # "reltol": 1e-16,
            # "abstol_ice_factor": 1e-14,  # symmetric with gas (default 1e-10 caused conservation errors)
            # "abstol_ice_min":    1e-25,  # symmetric with gas (default 1e-20)
            # "mxstep":            100_000,
            "negative_abundance_tol": 1e-6
        }

        # Run the Cloud model
        cloud = uclchem.model.Cloud(param_dict=param_dict)

        # Check for errors
        cloud.check_error()

        # Check element conservation
        print(f"\nElement conservation check for zeta = {zeta_value:.0e}:")
        cloud.check_conservation(element_list=["H", "N", "C", "O"])

        # Get dataframe
        df = cloud.get_dataframes()

        # Store results
        results_no_gar[zeta_label] = {
            "zeta": zeta_value,
            "dataframe": df,
            "model": cloud,
        }

        # Save to disk as CSV
        output_file = data_dir / f"no_gar_{zeta_label}_zeta.csv"
        df.to_csv(output_file, index=False)
        print(f"Saved results to: {output_file}")

    # ============================================================================
    # RUN MODELS WITH GAR
    # ============================================================================
    print("\n" + "=" * 80)
    print("PART 2: Running models WITH GAR (reactions enabled)")
    print("=" * 80)

    for zeta_label, zeta_value in zeta_values.items():
        print(f"\n{'=' * 80}")
        print(f"Running WITH-GAR model with zeta = {zeta_value:.0e}")
        print(f"{'=' * 80}")

        # Reset network to initial state (re-enables all reactions)
        network.reset_to_initial_state()

        print(f"All {len(gar_reaction_indices)} GAR reactions are enabled")

        # Set up parameter dictionary for Cloud model (same as no-GAR case)
        param_dict = {
            "endAtFinalDensity": False,  # stop at finalTime
            "freefall": False,  # don't increase density
            "initialDens": 1e4,  # starting density (cm^-3)
            "initialTemp": 10.0,  # temperature of gas (K)
            "finalTime": 1e6,  # final time (years)
            "rout": 0.1,  # radius of cloud in pc
            "baseAv": 10.0,  # visual extinction at cloud edge (high Av for dark cloud)
            "zeta": zeta_value,  # cosmic ray ionization rate
            "enforceChargeConservation": True,  # enforce charge conservation
            "negative_abundance_tol": 1e-6
        }

        # Run the Cloud model
        cloud = uclchem.model.Cloud(param_dict=param_dict)

        # Check for errors
        cloud.check_error()

        # Check element conservation
        print(f"\nElement conservation check for zeta = {zeta_value:.0e}:")
        cloud.check_conservation(element_list=["H", "N", "C", "O"])

        # Get dataframe
        df = cloud.get_dataframes()

        # Store results
        results_with_gar[zeta_label] = {
            "zeta": zeta_value,
            "dataframe": df,
            "model": cloud,
        }

        # Save to disk as CSV
        output_file = data_dir / f"with_gar_{zeta_label}_zeta.csv"
        df.to_csv(output_file, index=False)
        print(f"Saved results to: {output_file}")

    # ============================================================================
    # SAVE COMBINED RESULTS
    # ============================================================================

    # Save all results as pickle for easy loading later
    pickle_file_no_gar = data_dir / "baseline_no_gar_results.pkl"
    with open(pickle_file_no_gar, "wb") as f:
        pickle.dump(results_no_gar, f)

    pickle_file_with_gar = data_dir / "with_gar_results.pkl"
    with open(pickle_file_with_gar, "wb") as f:
        pickle.dump(results_with_gar, f)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\nAll results saved to: {data_dir}/")
    print(f"\nBaseline (no GAR) results: {pickle_file_no_gar}")
    print(f"GAR-enabled results: {pickle_file_with_gar}")

    print("\n✓ GAR comparison study completed successfully!")
    print("\nTested conditions:")
    for label, zeta in zeta_values.items():
        print(f"  - {label.capitalize()} cosmic ray rate (zeta = {zeta:.0e})")

    print("\nGAR reactions dynamically disabled/enabled:")
    for idx, rxn_str in gar_reactions_info:
        print(f"  - {rxn_str}")

    print("\nNext step: Run the plotting script to visualize the comparison.")
