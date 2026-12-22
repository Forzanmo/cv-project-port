# Owner setup guide

Two things that need your own accounts. Do not paste a key into a chat, a file in this folder, or a commit.

## Kaggle secrets for project 15

They let GitHub repeat project 15's baseline result (55.1% balanced accuracy). The 60.0% result comes from
`scripts/deepfake_artefacts.py`, which the workflow does not run; it stays reproducible on your machine only.

1. Sign in to Kaggle and open the [dataset page](https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection). Accept its
   terms if it asks.
2. Open https://www.kaggle.com/settings/api. Under **Legacy API Credentials** choose **Create Legacy API Key**. A file named
   `kaggle.json` downloads. The newer "Generate New Token" gives a different kind of key that this workflow does not read.
3. Open the file in a text editor. It holds a `username` and a `key`.
4. In a terminal in the repository folder, run these one at a time. Each asks for the value and hides it as you paste, so it
   stays out of your command history:

   ```bash
   gh secret set KAGGLE_USERNAME --repo Forzanmo/cv-project-port
   gh secret set KAGGLE_KEY --repo Forzanmo/cv-project-port
   ```

   Or in the browser: repository **Settings**, **Secrets and variables**, **Actions**, **New repository secret**, once for each name.
5. Delete `kaggle.json` from Downloads and empty the recycle bin.
6. Check the names (values are never shown), then start the run and watch it:

   ```bash
   gh secret list --repo Forzanmo/cv-project-port
   gh workflow run "Real-data rerun" --repo Forzanmo/cv-project-port --ref main
   gh run list --workflow "Real-data rerun" --repo Forzanmo/cv-project-port --limit 1
   ```

7. It worked if `reports/real_data_downloads.log` says `deepfake ok (Kaggle)`. The workflow commits its results to `main`, so run
   `git pull` afterwards.

If a key ever leaks, delete it on the same Kaggle page, create a new one and repeat step 4. Anyone who can push to the
repository can run workflows that use its secrets, so remove these two before inviting people you do not fully trust.

## Give the instructor access

1. Send the message in [`OWNER_CAPTURE_CHECKLIST.md`](OWNER_CAPTURE_CHECKLIST.md#message-for-the-ta) and wait for their GitHub usernames.
2. In the browser: repository **Settings**, **Collaborators**, **Add people**, type the username, check the profile is really theirs,
   and send. Or run this with the real username:

   ```bash
   gh api -X PUT repos/Forzanmo/cv-project-port/collaborators/THEIR_USERNAME
   ```

3. They must accept the invitation from their email or at https://github.com/Forzanmo/cv-project-port/invitations within 7 days.
4. Confirm it: their name appears when you run `gh api repos/Forzanmo/cv-project-port/collaborators --jq ".[].login"`.

A private repository owned by a personal account has no read-only role: collaborators can also push. The submitted
version is protected by its tag, `v1.0.0-submission`, only as long as nobody moves it. If you want strictly read-only access,
send a ZIP of the repository instead (**Code**, **Download ZIP**).
