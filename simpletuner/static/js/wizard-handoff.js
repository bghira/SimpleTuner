/**
 * Format the explicitly shared parts of a wizard handoff for the agent.
 */
(function (global) {
    const messageLimit = 4000;
    const credential = /(?:\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\b(?:hf_|gh[pousr]_|github_pat_|sk-|xox[baprs]-)[A-Za-z0-9_\-]{8,}|\b(?:bearer\s+|(?:api[_ -]?key|(?:access|session|auth)[_ -]?token|password|secret(?:[_ -]?access[_ -]?key)?)\s*[:=]\s*)\S+|-----BEGIN [^-]*PRIVATE KEY-----)/i;
    const url = /\b[a-z][a-z\d+.-]*:\/\/|[?&](?:x-amz-[\w-]+|x-goog-[\w-]+|sig|signature|token)=/i;

    function safeScalar(value) {
        if (typeof value === 'boolean' || Number.isFinite(value)) return value;
        if (typeof value !== 'string') return undefined;
        const text = value.trim();
        return text && !url.test(text) && !credential.test(text) ? text : undefined;
    }

    function safePath(value) {
        const path = safeScalar(value);
        if (typeof path !== 'string' || /[?@#\r\n\0]/.test(path) || /^[{[]/.test(path)) return undefined;
        if (/^[a-z][a-z\d+.-]*:/i.test(path) && !/^[a-z]:[\\/]/i.test(path)) return undefined;
        return path;
    }

    function setting(label, value) {
        const safe = safeScalar(value);
        return safe === undefined ? '' : `- ${label}: ${JSON.stringify(safe)}`;
    }

    function message(intro, groups, closing) {
        const opening = intro.filter(Boolean).join('\n\n');
        const included = [];
        let omitted = 0;

        const render = (sections, note = '') =>
            [opening, ...sections, note, closing].filter(Boolean).join('\n\n');
        // Reserve space to tell the agent when selections did not fit.
        const limit = messageLimit - 160;
        for (const [heading, lines] of groups) {
            const group = [];
            for (const line of lines.filter(Boolean)) {
                const projected = [...included, `${heading}\n${[...group, line].join('\n')}`];
                if (render(projected).length <= limit) group.push(line);
                else omitted++;
            }
            if (group.length) included.push(`${heading}\n${group.join('\n')}`);
        }
        const note = omitted ? `${omitted} selection(s) did not fit in this handoff. Ask me to confirm any missing details.` : '';
        return render(included, note);
    }

    const helpers = { message, safePath, safeScalar, setting };
    if (typeof module !== 'undefined' && module.exports) module.exports = helpers;
    else global.SimpleTunerWizardHandoff = helpers;
})(globalThis);
