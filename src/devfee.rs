//! The dev fee, stated plainly.
//!
//! SWARMTR takes 2.5% of mining effort for the address below. It is not hidden
//! and it is not optional, and this file is the whole of it: one round in forty
//! is mined to the development address instead of the operator's. Nothing is
//! deducted from a payout and nothing is sent anywhere afterwards.
//!
//! That matters for how the fee is paid. A miner's address is bound into every
//! nano's seed, so a block found during a fee round names the development
//! address as its miner and the chain's own emission pays it at the moment the
//! block confirms. There is no transfer transaction, no fee on top, nothing for
//! an operator to remit and nothing SWARMTR has to be trusted to do later. The
//! fee cannot be skimmed from an operator's block either, because re-pointing a
//! found block at another address would change the seed and so invalidate all
//! the work behind it.
//!
//! Because blocks are a lottery, 2.5% of effort means 2.5% of blocks on
//! average, not one block in forty exactly.

use matter_core::keys::Address;

/// Where the fee goes.
pub const DEV_ADDRESS: &str = "matter143v3t47m7r9543zrawy9963b91qmd9jc45ghc2vh92s3je3s2vs7txdndg";

/// One round in `FEE_EVERY` is mined for the development address: 1/40 = 2.5%.
pub const FEE_EVERY: u64 = 40;

/// The fee as a percentage, for anything that prints it.
pub const FEE_PERCENT: f64 = 100.0 / FEE_EVERY as f64;

/// Whose address this round mines to.
///
/// Rounds are equal in size, so counting them is counting trainings.
pub fn miner_for_round(round: u64, operator: &Address, dev: &Address) -> (Address, bool) {
    // Round 0 is the operator's: a rig that is stopped and started repeatedly
    // should not pay the fee first every time.
    if round % FEE_EVERY == FEE_EVERY - 1 { (*dev, true) } else { (*operator, false) }
}

/// Parsed once at start-up, so a broken constant is found immediately rather
/// than forty rounds in.
pub fn dev_address() -> Address {
    Address::parse(DEV_ADDRESS).expect("the built-in development address must parse")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_address_is_a_real_address() {
        let a = dev_address();
        assert_eq!(a.to_text(), DEV_ADDRESS, "it must round-trip exactly");
    }

    #[test]
    fn the_fee_is_two_and_a_half_percent_and_lands_where_it_should() {
        let operator = Address::parse("matter10wwpctmf7ys8j8j6bazktdyqs57ceqjmn22rsankb1z3szq0914kt8a1zc")
            .expect("test operator address");
        let dev = dev_address();
        let mut fee_rounds = 0u64;
        let total = 4_000u64;
        for round in 0..total {
            let (who, is_fee) = miner_for_round(round, &operator, &dev);
            assert_eq!(is_fee, who == dev, "the flag must agree with the address chosen");
            if is_fee {
                fee_rounds += 1;
                assert_eq!(who.to_text(), DEV_ADDRESS);
            } else {
                assert_eq!(who, operator);
            }
        }
        assert_eq!(fee_rounds, total / FEE_EVERY);
        assert!((fee_rounds as f64 * 100.0 / total as f64 - FEE_PERCENT).abs() < 1e-9);
    }

    #[test]
    fn a_restarted_rig_does_not_pay_the_fee_first() {
        let operator = Address::parse("matter10wwpctmf7ys8j8j6bazktdyqs57ceqjmn22rsankb1z3szq0914kt8a1zc").unwrap();
        let dev = dev_address();
        let (who, is_fee) = miner_for_round(0, &operator, &dev);
        assert!(!is_fee, "the first round of a run belongs to the operator");
        assert_eq!(who, operator);
    }
}
