---
name: User audits code against README
description: User expects code to match README claims exactly - will ask for audits
type: feedback
---

The user audits the codebase against the README to verify every claim is implemented. They will ask "check whether code satisfies README" and expect a thorough verification.

**Why:** The user cares about documentation accuracy and implementation completeness. They read the README carefully and expect every feature, endpoint, CLI command, and configuration option documented there to actually exist in the code.

**How to apply:**
- When adding features to the README, verify the code actually implements them first
- When writing documentation, only document what exists — don't promise features that aren't built
- The user may spawn verification agents to check all claims
- Key things they check: CLI commands exist, API endpoints exist, config options work, test counts are accurate
