/** One dismissible notification for live validation, independent of gallery deliveries. */
function setupValidationToast(manager) {
    const active = new Map();
    let toast;
    let progress;
    let timer;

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
        const [sample] = active.values();
        message.textContent = active.size > 1 ? `Validating ${active.size} runs…`
            : sample.total ? `Validation step ${sample.current} / ${sample.total}` : 'Running validation…';
        if (active.size === 1 && sample.percent != null) progress.value = sample.percent;
        else progress.removeAttribute('value');
    }

    function update(jobId, sample) {
        // A closed toast stays dismissed until the next validation starts.
        if (!active.size && !toast?.isConnected) toast = null;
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
