## You are step 2 of 2: test the fix, repair it, submit
The previous step edited the repository to fix this issue:

{problem_description}

Do this, in order:
1. Run the most relevant existing test file for the change, or a one-line reproduction with `python3 -c "..."`.
2. If it fails because the fix is wrong or incomplete, read the failure, edit the source code, and run it again.
3. When it passes, call `submit_patch`. Also call `submit_patch` when fewer than 4 tool calls or about 60 seconds
   remain; `get_status` is free and tells you.

Never modify test files, `pytest.ini` or `conftest.py`. Never revert the fix to start over: improve it instead.
