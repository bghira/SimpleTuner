#!/usr/bin/env bash
set -euo pipefail

# Libraries read credentials from their environment; do not persist them as logins.
if [[ -z ${HF_TOKEN:-} && -n ${HUGGING_FACE_HUB_TOKEN:-} ]]; then
    export HF_TOKEN="$HUGGING_FACE_HUB_TOKEN"
fi
if [[ -z ${WANDB_API_KEY:-} && -n ${WANDB_TOKEN:-} ]]; then
    export WANDB_API_KEY="$WANDB_TOKEN"
fi

if [[ ${1:-} == simpletuner && ${2:-} == server && -n ${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}} ]]; then
    install -d -m 700 "$HOME/.ssh"
    install -d -m 755 /run/sshd
    (umask 077; printf '%s\n' "${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}}" > "$HOME/.ssh/authorized_keys")
    chmod 600 "$HOME/.ssh/authorized_keys"
    ssh-keygen -A
    /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password
fi

exec "$@"
