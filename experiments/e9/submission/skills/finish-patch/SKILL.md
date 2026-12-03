---
name: finish-patch
description: Load this right before you call submit_patch. A short checklist that makes sure your fix is a real change to a source file and that it works, so the patch you submit is not empty, reverted, or only touching tests or scratch files.
---

# Finish the patch

Follow these steps in order, then call `submit_patch`.

1. **Check that a patch exists.** Call `get_status` (it is free). If `patch_size` is 0, your fix is not in the
   working tree: re-apply the edit to the source file before going on.
2. **Check what changed.** Run `git status --short` and `git diff --stat`. The fix must change at least one source
   file of the project. If only test files, new scratch files, or nothing changed, the fix is not in place yet:
   make the edit in the source file.
3. **Do not undo your fix.** If the fix looks wrong, edit it into a better fix. Do not revert it with
   `git checkout` or `git stash` and leave nothing behind.
4. **Run one quick check.** Run the most relevant existing test, or a one-line reproduction with
   `python3 -c "..."`. If it fails because of your change, fix the change.
5. **Clean up.** Delete scratch files you created (for example `repro.py`). Do not edit `pytest.ini` or
   `conftest.py`.
6. **Submit.** Call `submit_patch`.

If you have fewer than 3 tool calls or about 60 seconds left, skip step 4 and submit after steps 1 and 2.
