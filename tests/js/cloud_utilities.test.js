/**
 * Tests for cloud utilities module.
 *
 * Tests format helpers and wizard steps.
 */

// Mock UIHelpers
window.UIHelpers = {
    formatDuration: (seconds) => {
        if (!seconds) return '--';
        const hours = Math.floor(seconds / 3600);
        const minutes = Math.floor((seconds % 3600) / 60);
        if (hours > 0) {
            return `${hours}h ${minutes}m`;
        }
        return `${minutes}m`;
    },
};

// Load the utilities module
require('../../simpletuner/static/js/modules/cloud/utilities.js');

describe('cloudUtilityMethods', () => {
    let context;

    beforeEach(() => {
        // Create a fresh context with required state
        context = {
            jobs: [],
            statusFilter: null,
            jobSearchQuery: '',
            jobsSortOrder: 'desc',
            pollingStatus: {
                loading: false,
                active: false,
                preference: null,
            },
            wizardRequiresUpload: false,
            wizardTotalSteps: 3,
        };

        // Bind methods to context
        Object.keys(window.cloudUtilityMethods).forEach((key) => {
            if (typeof window.cloudUtilityMethods[key] === 'function') {
                context[key] = window.cloudUtilityMethods[key].bind(context);
            }
        });
    });

    describe('formatDuration', () => {
        test('handles null/undefined', () => {
            expect(context.formatDuration(null)).toBe('--');
            expect(context.formatDuration(undefined)).toBe('--');
            expect(context.formatDuration(0)).toBe('--');
        });

        test('formats minutes only', () => {
            expect(context.formatDuration(60)).toBe('1m');
            expect(context.formatDuration(120)).toBe('2m');
            expect(context.formatDuration(1800)).toBe('30m');
        });

        test('formats hours and minutes', () => {
            expect(context.formatDuration(3600)).toBe('1h 0m');
            expect(context.formatDuration(3660)).toBe('1h 1m');
            expect(context.formatDuration(7200)).toBe('2h 0m');
            expect(context.formatDuration(5400)).toBe('1h 30m');
        });
    });

    describe('formatCost', () => {
        test('handles null/undefined', () => {
            expect(context.formatCost(null)).toBe('--');
            expect(context.formatCost(undefined)).toBe('--');
        });

        test('formats costs with two decimal places', () => {
            expect(context.formatCost(0)).toBe('$0.00');
            expect(context.formatCost(1)).toBe('$1.00');
            expect(context.formatCost(10.5)).toBe('$10.50');
            expect(context.formatCost(99.99)).toBe('$99.99');
        });
    });

    describe('formatBytes', () => {
        test('handles zero/null', () => {
            expect(context.formatBytes(0)).toBe('0 B');
            expect(context.formatBytes(null)).toBe('0 B');
        });

        test('formats bytes', () => {
            expect(context.formatBytes(500)).toBe('500.0 B');
            expect(context.formatBytes(1023)).toBe('1023.0 B');
        });

        test('formats kilobytes', () => {
            expect(context.formatBytes(1024)).toBe('1.0 KB');
            expect(context.formatBytes(2048)).toBe('2.0 KB');
            expect(context.formatBytes(1536)).toBe('1.5 KB');
        });

        test('formats megabytes', () => {
            expect(context.formatBytes(1048576)).toBe('1.0 MB');
            expect(context.formatBytes(5242880)).toBe('5.0 MB');
        });

        test('formats gigabytes', () => {
            expect(context.formatBytes(1073741824)).toBe('1.0 GB');
            expect(context.formatBytes(2147483648)).toBe('2.0 GB');
        });
    });

    describe('getUploadStageTitle', () => {
        test('returns correct titles for known stages', () => {
            expect(context.getUploadStageTitle('scanning')).toBe('Scanning Files');
            expect(context.getUploadStageTitle('packaging')).toBe('Packaging Data');
            expect(context.getUploadStageTitle('uploading')).toBe('Uploading');
            expect(context.getUploadStageTitle('complete')).toBe('Complete');
            expect(context.getUploadStageTitle('error')).toBe('Error');
        });

        test('returns default for unknown stages', () => {
            expect(context.getUploadStageTitle('unknown')).toBe('Processing');
            expect(context.getUploadStageTitle('')).toBe('Processing');
        });
    });

    describe('statusColor', () => {
        test('returns correct colors for all statuses', () => {
            expect(context.statusColor('pending')).toBe('secondary');
            expect(context.statusColor('uploading')).toBe('info');
            expect(context.statusColor('queued')).toBe('info');
            expect(context.statusColor('running')).toBe('primary');
            expect(context.statusColor('completed')).toBe('success');
            expect(context.statusColor('failed')).toBe('danger');
            expect(context.statusColor('cancelled')).toBe('warning');
        });

        test('returns default for unknown status', () => {
            expect(context.statusColor('unknown')).toBe('secondary');
        });
    });

    describe('statusIcon', () => {
        test('returns correct icons for all statuses', () => {
            expect(context.statusIcon('pending')).toBe('fa-clock');
            expect(context.statusIcon('uploading')).toBe('fa-upload');
            expect(context.statusIcon('queued')).toBe('fa-hourglass-half');
            expect(context.statusIcon('running')).toBe('fa-play');
            expect(context.statusIcon('completed')).toBe('fa-check');
            expect(context.statusIcon('failed')).toBe('fa-times');
            expect(context.statusIcon('cancelled')).toBe('fa-ban');
        });

        test('returns default for unknown status', () => {
            expect(context.statusIcon('unknown')).toBe('fa-circle');
        });
    });

    describe('jobTypeIcon', () => {
        test('returns cloud icon for cloud jobs', () => {
            expect(context.jobTypeIcon('cloud')).toBe('fa-cloud');
        });

        test('returns desktop icon for local jobs', () => {
            expect(context.jobTypeIcon('local')).toBe('fa-desktop');
            expect(context.jobTypeIcon('other')).toBe('fa-desktop');
        });
    });

    describe('wizard step helpers', () => {
        test('wizardIsStep checks step equality', () => {
            expect(context.wizardIsStep(1, 1)).toBe(true);
            expect(context.wizardIsStep(2, 1)).toBe(false);
        });

        test('wizardIsStep handles "last" target', () => {
            context.wizardTotalSteps = 3;
            expect(context.wizardIsStep(3, 'last')).toBe(true);
            expect(context.wizardIsStep(2, 'last')).toBe(false);
        });

        test('wizardIsDataStep checks for data step with upload', () => {
            context.wizardRequiresUpload = true;
            expect(context.wizardIsDataStep(2)).toBe(true);
            expect(context.wizardIsDataStep(1)).toBe(false);

            context.wizardRequiresUpload = false;
            expect(context.wizardIsDataStep(2)).toBe(false);
        });

        test('wizardIsFinalStep checks for last step', () => {
            context.wizardTotalSteps = 4;
            expect(context.wizardIsFinalStep(4)).toBe(true);
            expect(context.wizardIsFinalStep(3)).toBe(false);
        });
    });
});
