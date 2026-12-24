/** One dismissible notification for live validation, independent of gallery deliveries. */
function setupValidationToast(manager) {
    const active = new Map();
    let toast;
    let progress;
    let timer;

    function formatEta(seconds) {
        if (seconds >= 3600) return window.UIHelpers.formatDuration(seconds);
        if (seconds >= 60) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
        return `${seconds}s`;
    }

    function countdown(eta, deadline) {
        const seconds = deadline ? Math.ceil((deadline - Date.now()) / 1000) : 0;
        eta.textContent = seconds > 0 ? `ETA ${formatEta(seconds)}` : 'Estimating ETA…';
        if (seconds > 0 && toast.isConnected) timer = setTimeout(() => countdown(eta, deadline), 1000);
    }

    function render(completed) {
        clearTimeout(timer);
        if (!active.size && !completed) {
            toast?.remove();
            toast = null;
            return;
        }
        if (!toast) {
            toast = window.showToast('Running validation…', 'info', 0);
            toast.classList.add('validation-toast');
            progress = document.createElement('progress');
            progress.max = 100;
            progress.setAttribute('aria-label', 'Validation progress');
            toast.querySelector('.toast-copy').append(progress);
        }
        const done = !active.size;
        toast.classList.toggle('success', done);
        toast.classList.toggle('info', !done);
        toast.querySelector('i').className = done ? 'fas fa-check-circle' : 'fas fa-images';
        const message = toast.querySelector('.toast-body');
        if (done) {
            message.textContent = 'Validation completed';
            progress.value = 100;
            timer = setTimeout(() => {
                toast.remove();
                toast = null;
            }, 3000);
            return;
        }
        if (active.size > 1) {
            message.textContent = `Validating ${active.size} runs…`;
            progress.removeAttribute('value');
            return;
        }
        const [sample] = active.values();
        const step = sample.total ? `Validation step ${sample.current} / ${sample.total}` : 'Running validation…';
        if (sample.prompts) {
            const {completed, total} = sample.prompts;
            const percent = Math.floor(100 * completed / total);
            const noun = total === 1 ? 'prompt' : 'prompts';
            message.textContent = `${completed} / ${total} ${noun} complete · ${percent}%`;
            const detail = document.createElement('div');
            detail.className = 'validation-detail';
            if (completed === total) {
                detail.textContent = 'Finalizing validation…';
            } else {
                detail.textContent = sample.total ? step : 'Running validation';
                const eta = document.createElement('span');
                countdown(eta, sample.deadline);
                detail.append(eta);
            }
            message.append(detail);
            progress.value = percent;
            return;
        }
        message.textContent = step;
        if (sample.percent != null) progress.value = sample.percent;
        else progress.removeAttribute('value');
    }

    function update(jobId, sample) {
        // A closed toast stays dismissed until the next validation starts.
        if (!active.size && !toast?.isConnected) toast = null;
        // A preview restarts its step counter for each resolution, never the prompt ETA.
        const previous = active.get(jobId);
        if (sample.prompts?.eta_seconds > 0) {
            const deadline = previous?.deadline && previous.prompts.completed === sample.prompts.completed
                ? previous.deadline : Date.now() + sample.prompts.eta_seconds * 1000;
            sample = { ...sample, deadline };
        }
        active.set(jobId, sample);
        render(false);
    }

    manager.addEventListener('lifecycle.stage', ({stage, job_id, is_replay}) => {
        if (is_replay || stage?.key !== 'validation') return;
        if (stage.status === 'running' || stage.status === 'pending') {
            update(job_id, { ...stage, percent: stage.total || stage.percent ? stage.percent : null });
        } else {
            active.delete(job_id);
            render(stage.status === 'completed');
        }
    });
    manager.addEventListener('validation_complete', data => {
        if (data.is_replay) return;
        active.delete(data.job_id);
        render(true);
    });
    function syncRuns({detail: runs}) {
        for (const run of runs) {
            if (run.validation && !run.terminal) update(run.job_id, run.validation);
            else if (active.delete(run.job_id)) render(run.validation_status === 'completed');
        }
    }

    window.addEventListener('training-runs', syncRuns);
    window.addEventListener('worker-training-runs', syncRuns);
}
