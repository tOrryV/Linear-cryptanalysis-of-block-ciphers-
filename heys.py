class HeysCipher:
    """
    Represent the 16-bit Heys block cipher based on an SP-network structure.

    This class implements the core transformations of the Heys cipher,
    including substitution, permutation, one-round encryption and decryption,
    and full encryption and decryption of a 16-bit block using round keys
    extracted from the master key.
    """

    def __init__(self, s_block, inv_s_block):
        """
        Initialize the Heys cipher with a substitution box and its inverse.

        This constructor stores the direct and inverse S-boxes that define
        the nonlinear layer of the cipher. These tables are later used in
        encryption, decryption, and inverse substitution operations.

        Parameters:
            s_block: A list of 16 integers representing the direct 4-bit S-box.
            inv_s_block: A list of 16 integers representing the inverse 4-bit S-box.

        Returns:
            Nothing. The method initializes the cipher object.
        """
        self.s_block = s_block
        self.inv_s_block = inv_s_block

    def substitution(self, number, enc=True):
        """
        Apply the substitution layer to all four 4-bit nibbles of a 16-bit value.

        This function splits the input 16-bit number into four 4-bit nibbles
        and applies either the direct S-box or the inverse S-box independently
        to each nibble. In the SP-network structure of the Heys cipher, this
        operation corresponds to the nonlinear substitution layer.

        Parameters:
            number: A 16-bit integer to which the substitution layer is applied.
            enc: A boolean flag indicating which table to use. If True, the direct
                 S-box is used; if False, the inverse S-box is used.

        Returns:
            A 16-bit integer obtained after applying substitution to all four nibbles.
        """
        result = 0
        block = self.s_block if enc else self.inv_s_block

        for block_index in range(4):
            shift = block_index * 4
            nibble = (number >> shift) & 0xF
            result |= block[nibble] << shift

        return result

    @staticmethod
    def permutation(number):
        """
        Apply the bit permutation layer to a 16-bit value.

        This function rearranges the bits of the input 16-bit number according
        to the fixed permutation rule of the Heys cipher. In the SP-network
        structure, this operation corresponds to the linear diffusion layer,
        which spreads the influence of output bits from one S-box across
        different positions in the next round.

        Parameters:
            number: A 16-bit integer to which the permutation is applied.

        Returns:
            A 16-bit integer obtained after permuting the input bits.
        """
        result = 0

        for block_index in range(4):
            for bit_index in range(4):
                bit = (number >> (4 * block_index + bit_index)) & 1
                result |= bit << (4 * bit_index + block_index)

        return result

    def encrypt_round(self, number, key):
        """
        Encrypt one round of the Heys cipher for a 16-bit block.

        This function performs one round transformation of the SP-network:
        XOR with the round key, substitution of all 4-bit nibbles, and
        then the bit permutation.

        Parameters:
            number: A 16-bit plaintext or intermediate state value.
            key: A 16-bit round key used in this round.

        Returns:
            A 16-bit integer representing the result after one encryption round.
        """
        result = number ^ key
        result = self.substitution(result, True)
        result = self.permutation(result)
        return result

    def decrypt_round(self, number, key):
        """
        Decrypt one round of the Heys cipher for a 16-bit block.

        This function applies the inverse round transformation used in this
        implementation: permutation, inverse substitution, and XOR with the
        round key.

        Parameters:
            number: A 16-bit ciphertext or intermediate state value.
            key: A 16-bit round key used in this round.

        Returns:
            A 16-bit integer representing the result after one decryption round.
        """
        result = self.permutation(number)
        result = self.substitution(result, False)
        result ^= key
        return result

    def encrypt(self, number, key):
        """
        Encrypt a 16-bit block using the full Heys cipher structure.

        This function splits the master key into seven 16-bit round keys,
        applies six encryption rounds, and then performs the final whitening
        XOR with the last round key.

        Parameters:
            number: A 16-bit plaintext block to be encrypted.
            key: A master key represented as an integer containing seven
                 consecutive 16-bit round keys.

        Returns:
            A 16-bit ciphertext block produced by full encryption.
        """
        round_keys = []

        for i in range(7):
            round_keys.append((key >> (16 * i)) & 0xFFFF)

        result = number

        for i in range(6):
            result = self.encrypt_round(result, round_keys[i])

        result ^= round_keys[6]

        return result

    def decrypt(self, number, key):
        """
        Decrypt a 16-bit block encrypted with the full Heys cipher.

        This function splits the master key into seven 16-bit round keys,
        removes the final whitening XOR, and then applies the inverse round
        transformations in reverse order.

        Parameters:
            number: A 16-bit ciphertext block to be decrypted.
            key: A master key represented as an integer containing seven
                 consecutive 16-bit round keys.

        Returns:
            A 16-bit plaintext block recovered after full decryption.
        """
        round_keys = []

        for i in range(7):
            round_keys.append((key >> (16 * i)) & 0xFFFF)

        result = number ^ round_keys[6]

        for i in reversed(range(6)):
            result = self.decrypt_round(result, round_keys[i])

        return result
