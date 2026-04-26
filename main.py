import pandas as pd
import analysis as a
from attack import recover_linear_key_candidates
from heys import HeysCipher
from utils import build_inverse_s_block, measure_time, create_statistical_materials


def main():
    """
    Run the full linear cryptanalysis workflow for the Heys cipher.

    This function initializes the Heys cipher, builds the S-box linear
    potential table, searches for high-potential 5-round linear
    approximations, prints the best and top approximation results,
    generates statistical materials for the attack, and then performs
    first-round key recovery using the M2 algorithm.
    """
    print("=" * 72)
    print("LINEAR CRYPTANALYSIS OF THE HEYS CIPHER")
    print("=" * 72)

    # --- 1. Initialize the cipher ---
    print("\n[1] Initializing the cipher...")
    print("=" * 72)

    s_block = [0xA, 0x9, 0xD, 0x6, 0xE, 0xB, 0x4, 0x5, 0xF, 0x1, 0x3, 0xC, 0x7, 0x0, 0x8, 0x2]
    inv_s_block = build_inverse_s_block(s_block)
    heys = HeysCipher(s_block, inv_s_block)

    print("S-box:         ", [hex(x) for x in s_block])
    print("Inverse S-box: ", [hex(x) for x in inv_s_block])

    # --- 2. Build the S-box linear potential table ---
    print("\n" + "=" * 72)
    print("[2] Building the S-box linear potential table...")
    print("=" * 72)

    lp_table, lp_time = measure_time(a.build_sbox_lp_table, s_block)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    print(pd.DataFrame(lp_table).round(3))
    print(f"\n[+] S-box linear potential table built in {lp_time:.6f} s")

    # --- 3. Search for 5-round linear approximations ---
    print("\n" + "=" * 72)
    print("[3] Searching for high-potential 5-round linear approximations...")
    print("=" * 72)

    all_results, all_results_time = measure_time(
        a.search_all_five_round_approximations,
        lp_table,
        heys,
        0.0001
    )
    print(f"\n[+] 5-round linear approximations found in {all_results_time:.6f} s")

    # --- 4. Print the best approximation for each input mask ---
    print("\n" + "=" * 72)
    print("[4] Best 5-round linear approximation for each input mask")
    print("=" * 72)

    a.print_approximations(all_results, mode="best_per_alpha")

    # --- 5. Sort all found approximations globally ---
    sorted_approximations = a.sort_all_approximations(all_results)

    print("\n" + "=" * 72)
    print("[5] Number of 5-round linear approximations")
    print("=" * 72)
    print("Number of 5-round linear approximations:", len(sorted_approximations))

    # --- 6. Print the top global approximations ---
    print("\n" + "=" * 72)
    print("[6] Top 10 global 5-round linear approximations")
    print("=" * 72)

    a.print_approximations(sorted_approximations, mode="top", limit=10)

    # --- 7. Generate statistical materials for the M2 attack ---
    print("\n" + "=" * 72)
    print("[7] Generating plaintext-ciphertext pairs for the M2 attack...")
    print("=" * 72)

    statistical_materials, statistical_materials_time = measure_time(
        create_statistical_materials,
        10000,
        heys,
        0,
        "heys.exe",
        1,
        None,
        5,
        2048
    )

    texts_after_first_round, cipher_texts = statistical_materials

    print(f"\n[+] Statistical materials generated in {statistical_materials_time:.6f} s")
    print(f"First-round states shape: {texts_after_first_round.shape}")
    print(f"Ciphertexts shape:        {cipher_texts.shape}")
    print(f"Sample first-round states for key 0x0000: {texts_after_first_round[0][:10]}")
    print(f"Sample ciphertexts:                      {cipher_texts[:10]}")

    # --- 8. Recover first-round key candidates using Algorithm M2 ---
    print("\n" + "=" * 72)
    print("[8] Recovering first-round key candidates using Algorithm M2...")
    print("=" * 72)

    selected_approximations = sorted_approximations[:500]

    key_recovery_result, key_recovery_time = measure_time(
        recover_linear_key_candidates,
        selected_approximations,
        texts_after_first_round,
        cipher_texts,
        100,
        2048,
        5
    )

    keys_candidates, sorted_key_candidates = key_recovery_result

    print(f"\n[+] First-round key recovery completed in {key_recovery_time:.6f} s")

    print("\nTop 10 first-round key candidates:")
    for key, hit_count in sorted_key_candidates[:10]:
        print(f"key = 0x{key:04X}, hits = {hit_count}")


if __name__ == '__main__':
    main()
