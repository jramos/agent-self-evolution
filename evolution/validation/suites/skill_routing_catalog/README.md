# Skill-routing catalog snapshot

The 45 skills the `skill_routing.jsonl` suite routes over, staged for the agent as one
plugin (`--skills-src`). Each skill directory holds only its `SKILL.md`, copied byte for
byte from the source plugin. Sibling files (`references/`, scripts, templates) are
omitted: routing reads only a skill's frontmatter (name and description) when choosing
which skill to invoke, so links in a skill body that point to those files are left
dangling on purpose.

| Source plugin | Marketplace | Version | Skills | License |
|---|---|---|---|---|
| fullstack-dev-skills | fullstack-dev-skills | 0.4.12 | 30 | MIT (`LICENSE-fullstack-dev-skills`) |
| superpowers | claude-plugins-official | 7.0.2 | 15 | MIT (`LICENSE-superpowers`) |

Both license files are copied verbatim from the plugins. `manifest.json` lists every
file's sha256, each source's version, license hash and skill list, and the catalog's
`tree_sha256`: `evolution.validation.validator.skills_tree_sha256` over every file here
except the root `manifest.json` (sha256 of the sorted `"<relpath>\0<file sha256>\n"`
lines). A run records the same hash as `run_inputs.skills_src_tree_sha256`.
