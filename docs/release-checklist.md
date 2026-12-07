# CropCare AI release checklist

## Release history

- [v1.0](https://github.com/leelaprasadkr/CropCare---AI/releases/tag/v1.0) is the published course snapshot. It includes M3 upload validation and the M4 analytics dashboard.
- The M3 record classes and backup workflow landed after v1.0 in [PR #6](https://github.com/leelaprasadkr/CropCare---AI/pull/6). [PR #7](https://github.com/leelaprasadkr/CropCare---AI/pull/7) added stricter backup validation and improved restore ordering. The patch release includes both changes.

## Release and assessment checks

- [ ] Record each member's genuine peer review for the course assessment. Link feedback to the relevant pull request, including PR #6 or #7 for persistence.
- [ ] Verify the deployed Streamlit app with a supported leaf, a corrupt upload, and an optional manual demo label. Check the English and Kannada views.
- [ ] Download a JSON backup, open a new browser session, and restore it. Confirm the imported records appear once, the timeline order is correct, and thumbnails remain session-only.
- [ ] Confirm manual demo labels stay outside the AI confidence average and the filtered CSV matches the dashboard.
- [ ] Check the release points to the intended tested commit and review the notes before publishing.
- [ ] Verify each personal GitHub profile README and pinned repositories, plus the runnable Unit 3 and Unit 4 portfolio. Submit the personal repository and group repository links, including the original `v1.0` tag, in the LMS.

## Scope

History backups are opt-in and kept on the user's device. Optimizer experiments have synthetic smoke-test coverage. Full-dataset optimizer comparisons remain separate from this release.

OpenAI Codex assisted with implementation, tests and documentation. Teammates record any review or verification they personally perform.
