#!/usr/bin/env bash
set -euo pipefail

# Libraries read credentials from their environment; do not persist them as logins.
if [[ -z ${HF_TOKEN:-} && -n ${HUGGING_FACE_HUB_TOKEN:-} ]]; then
    export HF_TOKEN="$HUGGING_FACE_HUB_TOKEN"
fi
if [[ -z ${WANDB_API_KEY:-} && -n ${WANDB_TOKEN:-} ]]; then
    export WANDB_API_KEY="$WANDB_TOKEN"
fi

if [[ ${SIMPLETUNER_DISABLE_SSH:-0} != 1 ]]; then
    public_key=${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}}
    if [[ -n $public_key ]]; then
        install -d -m 700 "$HOME/.ssh"
        (umask 077; printf '%s\n' "$public_key" > "$HOME/.ssh/authorized_keys")
        chmod 600 "$HOME/.ssh/authorized_keys"
    fi
    mkdir -p /etc/ssh /run/sshd
    ssh-keygen -A >/dev/null
    /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password
fi

exec "$@"
