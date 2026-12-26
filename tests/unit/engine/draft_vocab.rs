//! Boundary cases for the MTP draft mask and full-head fallback.
use super::*;

#[test]
fn active_pages_follow_the_session_and_never_leak_across_forks() {
    let mut vocab = DraftVocab::default();
    vocab.note(0, &[0, DRAFT_CORE_ROWS as u32 - 1, DRAFT_SPECIAL_FROM as u32]);
    assert_eq!(vocab.active, [0; DRAFT_MASK_WORDS]);
    vocab.note(3, &[DRAFT_CORE_ROWS as u32, DRAFT_LOW_ROWS as u32 - 1]);
    assert_eq!(vocab.active[0], 1);
    assert_eq!(vocab.active[DRAFT_MASK_WORDS - 1], 1 << 31);
    assert!(!vocab.wide(5));
    assert_eq!(vocab.at(5), vocab);
    assert_eq!(vocab.at(3), DraftVocab::default());
    vocab.note(5, &[DRAFT_LOW_ROWS as u32]);
    assert!(vocab.wide(6));
    assert!(!vocab.wide(5 + WIDE_WINDOW));
}
