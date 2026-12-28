# Changelog

## 0.6.1 (release candidate)

- Added a fresh-install recipe with conflict checks for the previous provider and guard names.
- Turned Muse Code contributor mode off per request without modifying the user's CLI settings.
- Cleaned up remaining processes in the CLI's dedicated process group after a successful response, before reaping the group leader. This is not an OS sandbox or protection against processes leaving the group.
- Clarified the billing, data-flow, tool-provenance, and compatibility limits.

## 0.6.0

- Renamed the provider to `muse-code` and its MoA companion to `muse-code-guard`.
- Made direct use through the signed-in Muse Code CLI the primary setup. MoA remains optional.

## 0.5.2

- Raised the exact serialized prompt limit from 256 KiB to 512 KiB.
