/**
 * Cloud Dashboard - Utility Methods Module
 *
 * Format helpers, computed properties, and general utilities.
 */

window.cloudUtilityMethods = {
    // NOTE: All getters moved to index.js final return object to avoid spread evaluation issues
    // Wizard step helpers kept as methods that call getters (getters defined in index.js)

    wizardIsStep(step, target) {
        // For final step: target can be 'last' to auto-calculate
        if (target === 'last') {
            return step === this.wizardTotalSteps;
        }
        return step === target;
    },

    wizardIsDataStep(step) {
        return step === 2 && this.wizardRequiresUpload;
    },

    wizardIsFinalStep(step) {
        return step === this.wizardTotalSteps;
    },

    formatDuration(seconds) {
        return window.UIHelpers?.formatDuration(seconds) || '--';
    },

    getUploadStageTitle(stage) {
        const titles = {
            'scanning': 'Scanning Files',
            'packaging': 'Packaging Data',
            'uploading': 'Uploading',
            'complete': 'Complete',
            'error': 'Error',
        };
        return titles[stage] || 'Processing';
    },

    formatCost(cost) {
        if (cost === null || cost === undefined) return '--';
        return `$${cost.toFixed(2)}`;
    },

    formatDateCompact(isoString, compact = false) {
        if (!isoString) return '--';
        // Use compact relative time on mobile or when compact flag is set
        if (compact || window.innerWidth < 768) {
            return window.UIHelpers?.formatRelativeTime(isoString, { compact: true }) || '--';
        }
        return window.UIHelpers?.formatDateTime(isoString) || '--';
    },

    formatBytes(bytes) {
        if (!bytes) return '0 B';
        const units = ['B', 'KB', 'MB', 'GB'];
        let i = 0;
        while (bytes >= 1024 && i < units.length - 1) {
            bytes /= 1024;
            i++;
        }
        return `${bytes.toFixed(1)} ${units[i]}`;
    },

    statusColor(status) {
        const colors = {
            'pending': 'secondary',
            'uploading': 'info',
            'queued': 'info',
            'running': 'primary',
            'completed': 'success',
            'failed': 'danger',
            'cancelled': 'warning',
        };
        return colors[status] || 'secondary';
    },

    statusIcon(status) {
        const icons = {
            'pending': 'fa-clock',
            'uploading': 'fa-upload',
            'queued': 'fa-hourglass-half',
            'running': 'fa-play',
            'completed': 'fa-check',
            'failed': 'fa-times',
            'cancelled': 'fa-ban',
        };
        return icons[status] || 'fa-circle';
    },

    jobTypeIcon(jobType) {
        return jobType === 'cloud' ? 'fa-cloud' : 'fa-desktop';
    },
};
