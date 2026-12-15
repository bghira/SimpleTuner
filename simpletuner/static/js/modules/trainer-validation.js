/**
 * Trainer Validation Module
 * Handles form validation and payload preparation
 */

export class TrainerValidation {
    constructor(callbackUrl) {
        this.callbackUrl = callbackUrl;
    }

    /**
     * Get form payload and validate
     */
    getPayload(form) {
        const formData = new FormData(form);
        const payload = {
            trainer_config: {},
            dataloader_config: [],
            webhook_config: [
                {
                    webhook_type: "raw",
                    callback_url: `${this.callbackUrl}/callback`,
                    log_level: "info"
                }
            ],
            job_id: formData.get('job_id')
        };

        // Process form data
        for (const [key, value] of formData.entries()) {
            if (key.startsWith('--')) {
                const element = document.querySelector(`[name="${key}"]`);
                if (element?.type === 'checkbox') {
                    if (element.checked) {
                        payload.trainer_config[key] = 'true';
                    }
                } else if (value) {
                    payload.trainer_config[key] = value;
                }
            } else if (key === 'dataloader_config') {
                try {
                    payload.dataloader_config = JSON.parse(value);
                } catch (error) {
                    throw new Error('Invalid JSON for Dataloader Config');
                }
            } else if (key === '--discord_webhooks') {
                try {
                    const discordWebhooks = JSON.parse(value);
                    // Add user-configured Discord webhooks to the list
                    if (Array.isArray(discordWebhooks) && discordWebhooks.length > 0) {
                        payload.webhook_config.push(...discordWebhooks);
                    }
                } catch (error) {
                    console.warn('Invalid JSON for Discord Webhooks, skipping');
                }
            }
        }

        return payload;
    }

    /**
     * Check for mutual exclusivity of epochs and steps
     */
    validateEpochsSteps(numEpochs, maxSteps) {
        const epochs = parseInt(numEpochs) || 0;
        const steps = parseInt(maxSteps) || 0;

        if (epochs === 0 && steps === 0) {
            return {
                valid: false,
                error: "Either num_train_epochs or max_train_steps must be greater than 0."
            };
        }

        return { valid: true };
    }

    /**
     * Validate required fields
     */
    validateRequiredFields(form) {
        const requiredFields = form.querySelectorAll('[required]');
        const errors = [];

        requiredFields.forEach(field => {
            if (!field.value.trim()) {
                const label = field.closest('.mb-3')?.querySelector('label')?.textContent || field.name;
                errors.push(`${label} is required`);
            }
        });

        return errors;
    }
}
