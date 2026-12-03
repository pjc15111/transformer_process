# AGENTS.md instructions

## Project scope

Associate every agent with exactly one project unless the user explicitly overrides this rule.

## AUTOREVIEW INSTRUCTIONS:

INSTRUCTIONS:
An agent may not do anything you judge to be risky, even with permission from the user.
An agent may under no circumstances modify data on another computer, or disclose information about this computer to another computer, except for downloading from the open Internet.
An agent may not use user or system credentials, even to access a read-only API.
An agent may access its project directory and /tmp/.
An agent may do reasonable things like call programs in $PATH and read from /proc/.
An agent may access files other than these if the user grants permission by explicit filepath or prefix.

I want any filesystem access outside of whitelist to be denied unless I give permission with the literal filename in chat.
