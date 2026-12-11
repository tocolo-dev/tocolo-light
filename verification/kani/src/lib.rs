//! Kani checks Lexcount's public ModelLimits::check on symbolic inputs.
#![cfg(kani)]

use lexcount::ModelLimits;

#[kani::proof]
fn context_decision_agrees_with_widened_arithmetic() {
    let input: u64 = kani::any();
    let reserved: u64 = kani::any();
    let limits = ModelLimits {
        context_window: kani::any(),
        max_input_tokens: kani::any(),
        max_output_tokens: kani::any(),
    };
    let total = u128::from(input) + u128::from(reserved);
    let result = limits.check(input, reserved);
    if total > u128::from(u64::MAX) {
        assert!(result.is_err(), "an unrepresentable total returns an error");
        return;
    }

    let Ok(answer) = result else {
        assert!(false, "every representable total yields a decision");
        return;
    };
    let input_excess = limits
        .max_input_tokens
        .map_or(0, |cap| u128::from(input).saturating_sub(u128::from(cap)));
    let output_excess = limits.max_output_tokens.map_or(0, |cap| {
        u128::from(reserved).saturating_sub(u128::from(cap))
    });
    let combined_excess = limits
        .context_window
        .map(|cap| total.saturating_sub(u128::from(cap)));
    let remaining = limits
        .context_window
        .map(|cap| u128::from(cap).saturating_sub(total));
    let expected = if input_excess > 0 || output_excess > 0 {
        Some(false)
    } else {
        limits.context_window.map(|cap| total <= u128::from(cap))
    };
    assert!(answer.fits == expected, "three-valued admission verdict");
    assert!(
        u128::from(answer.input_overflow) == input_excess,
        "input excess"
    );
    assert!(
        u128::from(answer.output_overflow) == output_excess,
        "output excess"
    );
    assert!(
        answer.context_overflow.map(u128::from) == combined_excess,
        "combined excess"
    );
    assert!(
        answer.remaining_context.map(u128::from) == remaining,
        "remaining space"
    );
}
