# Component Owners workflow

The [Component Owners workflow](workflows/component-owners.yml) uses
`pull_request_target` to assign owners and request reviews on fork pull requests.
The pinned action reads [owner configuration](component_owners.yml) from the
pull request's base commit and compares commits through the GitHub API. Keep
the workflow free of steps that check out or execute pull request code.

## Enable the workflow

GitHub blocks `pull_request_target` by default in public repositories.
Before enabling the workflow, confirm the pinned revision is on `main` and
review **Settings → Actions → Policy insights** and any inherited policies.
For the zero-job failures tracked in [#320](https://github.com/alibaba/loongsuite-python/issues/320),
start with [run 48568626661](https://github.com/alibaba/loongsuite-python/actions/runs/48568626661).

A repository administrator can create an **Active** Actions event policy under
**Settings → Actions → Policies**. Include exactly
`.github/workflows/component-owners.yml` as the workflow path and set the allowed
event to `pull_request_target`. Check that the workflow is enabled and that the
effective policies permit the qualifying pull request event.
[GitHub Actions policy documentation](https://docs.github.com/en/actions/how-tos/administer/control-workflow-execution)

## Verify recovery

1. Open a controlled fork pull request against `main`, or push a new commit to
   one, with a change under `instrumentation-loongsuite/`. Choose a configured
   collaborator who can be assigned and requested for review and who has not
   already been assigned, requested, or reviewed the pull request. Use a PR
   author who is outside the configured owner set and the ignored-author list.
2. Record the run ID and pull request head SHA. Confirm that **Auto Assign
   Owners** was created and that its action step succeeded and found the
   expected owner. The job uses `continue-on-error`, so inspect the step.
3. Confirm that the owner appears in both the PR assignees and requested
   reviewers, and check the PR timeline for the corresponding events. If the
   run still has zero jobs, check Policy insights using the new run ID.
