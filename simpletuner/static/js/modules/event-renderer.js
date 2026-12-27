/**
 * Event Renderer - Renders SSE callback events into the event dock
 * Handles validation images, debug images, and all other event types
 */

(function(window) {
    'use strict';

    var EventRenderer = (function() {
        var eventList = null;
        var maxEvents = 500;
        var processedEventIds = new Set(); // Track processed event IDs to prevent duplicates
        var listenersRegistered = false; // Track if event listeners are already registered
        var severityIcons = {
            'success': 'fas fa-check-circle text-success',
            'info': 'fas fa-info-circle text-info',
            'warning': 'fas fa-exclamation-triangle text-warning',
            'error': 'fas fa-exclamation-circle text-danger',
            'danger': 'fas fa-exclamation-circle text-danger',
            'critical': 'fas fa-times-circle text-danger',
            'debug': 'fas fa-bug text-secondary',
            'secondary': 'fas fa-info-circle text-secondary'
        };

        var eventTypeIcons = {
            'validation': 'fas fa-check-double text-success',
            'validation_complete': 'fas fa-check-double text-success',
            'checkpoint': 'fas fa-save text-primary',
            'progress': 'fas fa-chart-line text-info',
            'debug': 'fas fa-bug text-muted',
            'error': 'fas fa-exclamation-triangle text-danger',
            'notification': 'fas fa-bell text-muted'
        };

        function init() {
            eventList = document.getElementById('eventList');
            if (!eventList) {
                console.warn('[EventRenderer] eventList element not found');
                return;
            }

            // Clear placeholder loading message but keep any existing events
            const firstChild = eventList.firstElementChild;
            if (
                eventList.childElementCount <= 1 &&
                firstChild &&
                firstChild.classList.contains('text-muted')
            ) {
                eventList.innerHTML = '';
            }

            // Register SSE listeners
            if (window.sseManager) {
                registerListeners();
            } else {
                // Wait for SSE manager to be ready
                setTimeout(init, 500);
            }
        }

        function registerListeners() {
            // Prevent double-registration of listeners
            if (listenersRegistered) {
                console.log('[EventRenderer] Listeners already registered, skipping');
                return;
            }

            var callbackTypes = ['validation', 'checkpoint', 'progress', 'alert', 'status', 'job', 'debug', 'metric'];

            callbackTypes.forEach(function(type) {
                window.sseManager.addEventListener('callback:' + type, function(payload) {
                    renderCallbackEvent(type, payload);
                });
            });

            // Also listen for direct event types
            // window.sseManager.addEventListener('notification', function(payload) {
            //     renderEvent('notification', payload);
            // });

            // window.sseManager.addEventListener('error', function(payload) {
            //     renderEvent('error', payload);
            // });

            listenersRegistered = true;
            console.log('[EventRenderer] Registered SSE event listeners');
        }

        function renderCallbackEvent(category, payload) {
            // Only completed validations belong in the event dock.
            if (payload.type === 'validation.image' || payload.type === 'validation.text') {
                return;
            }

            // Check for duplicate events by ID or content hash
            var eventId = payload.id;

            // If no ID, generate a content hash for deduplication
            if (!eventId) {
                var contentKey = (payload.worker_id || payload.job_id || '') + ':' +
                               (payload.timestamp || '') + ':' +
                               (payload.type || category) + ':' +
                               (payload.headline || payload.body || payload.message || '');
                // Simple hash function
                var hash = 0;
                for (var i = 0; i < contentKey.length; i++) {
                    var char = contentKey.charCodeAt(i);
                    hash = ((hash << 5) - hash) + char;
                    hash = hash & hash; // Convert to 32bit integer
                }
                eventId = 'synth:' + hash;
            }

            if (eventId && processedEventIds.has(eventId)) {
                // Skip duplicate event
                return;
            }

            // Mark event as processed
            if (eventId) {
                processedEventIds.add(eventId);

                // Limit size of processed IDs set to prevent memory issues
                if (processedEventIds.size > maxEvents * 2) {
                    // Remove oldest half of IDs (convert to array, remove first half, convert back to Set)
                    var idsArray = Array.from(processedEventIds);
                    processedEventIds = new Set(idsArray.slice(idsArray.length / 2));
                }
            }

            var eventType = category;
            var message = payload.headline || payload.body || payload.message || '';
            var severity = payload.severity || 'info';
            var images = payload.images || [];
            var videos = payload.videos || [];
            var audios = payload.audios || [];

            renderEvent(eventType, {
                replay: payload.is_replay,
                message: message,
                severity: severity,
                images: images,
                videos: videos,
                audios: audios,
                timestamp: payload.timestamp || payload.timestamp_display || new Date().toISOString(),
                globalStep: payload.data?.global_step,
                jobId: payload.job_id,
                workerId: payload.worker_id,
                workerName: payload.worker_name
            });
        }

        function renderEvent(type, data) {
            if (!eventList || window.eventHandler.wasCleared(data.timestamp)) return;

            var eventItem = createEventElement(type, data);
            if (!eventItem) return;

            if (data.replay) {
                window.eventHandler.queueReplayedEvent(eventItem);
            } else {
                window.eventHandler.addEventItems([eventItem]);
            }
        }

        function createEventElement(type, data) {
            var message = escapeHtml(data.message || '');
            if (!message) return null;

            var severity = data.severity || 'info';
            var timestamp = formatTimestamp(data.timestamp);
            var severityClass = getSeverityClass(severity);
            var eventItem = document.createElement('div');
            eventItem.className = 'event-item border-bottom py-2';

            const step = Number.isSafeInteger(data.globalStep) && data.globalStep >= 0 ? data.globalStep : null;
            const gallery = ['validation', 'validation_complete'].includes(type) && createValidationGallery(data, timestamp, step);
            if (gallery) {
                eventItem.classList.add('event-item-validation-media');
                if (step !== null) {
                    eventItem.dataset.globalStep = step;
                    if (data.jobId) eventItem.dataset.jobId = data.jobId;
                }
                eventItem.innerHTML = '<div hidden><div class="event-headline">' + message +
                    '</div><small class="timestamp">' + timestamp + '</small></div>';
                eventItem.append(gallery);
                if (data.audios?.length) {
                    eventItem.insertAdjacentHTML('beforeend', renderAudios(data.audios, message, type, data.replay));
                }
            } else {
                const media = renderImages(data.images || [], message, type) +
                    renderVideos(data.videos || [], message) + renderAudios(data.audios || [], message, type, data.replay);
                eventItem.innerHTML = '<div class="d-flex align-items-start">' +
                    '<i class="' + getEventIcon(type, severity) + ' me-2 mt-1"></i>' +
                    '<div class="flex-grow-1">' +
                    '<div class="event-headline text-' + severityClass + '">' + message + '</div>' +
                    media + '<small class="text-muted">' + timestamp + '</small></div></div>';
            }

            if (data.workerId) {
                eventItem.dataset.workerId = data.workerId;
                eventItem.dataset.workerName = data.workerName || '';
                const entry = eventItem.querySelector('.flex-grow-1');
                if (entry) {
                    const source = document.createElement('small');
                    source.className = 'text-muted event-source';
                    source.textContent = data.workerName || data.workerId;
                    entry.prepend(source);
                }
            }
            if (typeof severity === 'string') {
                eventItem.dataset.severity = severity.toLowerCase();
            }
            if (type) {
                eventItem.dataset.messageType = String(type);
            }
            return eventItem;
        }

        function createValidationGallery(data, timestamp, step) {
            const gallery = document.createElement('div');
            gallery.className = 'event-validation-gallery';
            const stepLabel = step === null ? null : `Step ${step.toLocaleString()}`;
            const source = [stepLabel, data.workerName || data.workerId, timestamp].filter(Boolean).join(' · ');

            for (const [tag, outputs, normalizeSrc] of [
                ['img', data.images || [], normalizeImageSrc],
                ['video', data.videos || [], normalizeVideoSrc],
            ]) {
                const isVideo = tag === 'video';
                for (const [index, output] of outputs.entries()) {
                    const src = normalizeSrc(output);
                    if (!src) continue;

                    const button = document.createElement('button');
                    button.type = 'button';
                    button.className = 'event-validation-preview';
                    button.dataset.lightbox = isVideo ? 'event-videos' : 'event-images';
                    button.dataset.lightboxLabel = data.message;
                    button.dataset.lightboxIndex = index;
                    button.title = source ? data.message + ' · ' + source : data.message;
                    button.setAttribute('aria-haspopup', 'dialog');
                    button.setAttribute('aria-label', 'Open ' + (isVideo ? 'video' : 'image') + ' for ' + button.title);

                    const thumbnail = document.createElement('span');
                    thumbnail.className = 'event-validation-thumbnail';
                    const media = document.createElement(tag);
                    media.className = isVideo ? 'event-video' : 'event-image';
                    if (isVideo) {
                        media.preload = 'metadata';
                        media.muted = true;
                        media.playsInline = true;
                    } else {
                        media.alt = data.message;
                        media.loading = 'lazy';
                        media.decoding = 'async';
                    }
                    if (data.replay) {
                        const retained = src.startsWith('/api/events/');
                        const original = retained ? window.ServerConfig.getEndpointUrl(src) : src;
                        button.dataset.lightboxSrc = original;
                        media.dataset.previewSrc = retained && !isVideo ? original + '?thumbnail=true' : original;
                    } else {
                        media.src = src;
                    }
                    thumbnail.append(media);
                    if (isVideo) {
                        const play = document.createElement('i');
                        play.className = 'fas fa-play event-validation-play';
                        play.setAttribute('aria-hidden', 'true');
                        thumbnail.append(play);
                    }

                    const caption = document.createElement('span');
                    caption.className = 'event-validation-caption';
                    caption.textContent = data.message;
                    button.append(thumbnail, caption);
                    if (source) {
                        const details = document.createElement('small');
                        details.className = 'event-validation-source';
                        details.textContent = source;
                        button.append(details);
                    }
                    gallery.append(button);
                }
            }

            return gallery.childElementCount ? gallery : null;
        }

        function renderImages(images, alt, eventType) {
            if (!images.length) return '';
            var imagesHTML = '<div class="event-images d-flex flex-wrap gap-2 mt-2">';
            var altText = escapeHtml(alt || 'Event image');
            var group = escapeHtml(eventType || 'event');

            images.forEach(function(image, idx) {
                var src = normalizeImageSrc(image);
                if (!src) return;

                imagesHTML +=
                    '<img src="' + escapeHtml(src) + '" ' +
                    'alt="' + altText + '" ' +
                    'class="event-image img-fluid rounded border cursor-pointer" ' +
                    'loading="lazy" ' +
                    'data-lightbox="event-images" ' +
                    'data-lightbox-group="event-' + group + '" ' +
                    'data-lightbox-index="' + idx + '" />';
            });

            imagesHTML += '</div>';
            return imagesHTML;
        }

        function renderAudios(audios, alt, eventType, replay) {
            if (!audios.length) return '';
            var audiosHTML = '<div class="event-audios d-flex flex-column gap-2 mt-2">';
            var group = escapeHtml(eventType || 'event');
            var altText = escapeHtml(alt || 'Event audio');

            audios.forEach(function(audio, idx) {
                var src = normalizeAudioSrc(audio);
                if (src?.startsWith('/api/events/')) src = window.ServerConfig.getEndpointUrl(src);
                if (!src) return;

                audiosHTML +=
                    '<audio src="' + escapeHtml(src) + '" ' +
                    'aria-label="' + altText + '" ' +
                    'class="event-audio w-100" ' +
                    'data-audio-group="event-' + group + '" ' +
                    'data-audio-index="' + idx + '" ' +
                    'controls preload="' + (replay ? 'none' : 'metadata') + '"></audio>';
            });

            audiosHTML += '</div>';
            return audiosHTML;
        }

        function renderVideos(videos, alt) {
            if (!videos.length) return '';
            var videosHTML = '<div class="event-videos d-flex flex-wrap gap-2 mt-2">';
            var altText = escapeHtml(alt || 'Event video');

            videos.forEach(function(video) {
                var src = normalizeVideoSrc(video);
                if (!src) return;

                videosHTML +=
                    '<video src="' + escapeHtml(src) + '" ' +
                    'aria-label="' + altText + '" ' +
                    'class="event-video img-fluid rounded border" ' +
                    'controls muted playsinline loop></video>';
            });

            videosHTML += '</div>';
            return videosHTML;
        }

        function normalizeImageSrc(image) {
            if (!image) return null;

            if (typeof image === 'string') {
                var value = image.trim();
                if (!value) return null;

                // Already a data URI or URL
                if (value.startsWith('data:') || value.startsWith('http://') ||
                    value.startsWith('https://') || value.startsWith('//')) {
                    return value;
                }

                // Assume base64
                if (/^[A-Za-z0-9+/]+=*$/.test(value)) {
                    return 'data:image/png;base64,' + value;
                }

                return value;
            }

            if (typeof image === 'object') {
                var data = image.src || image.url || image.data || image.base64 || image.image || image.image_base64;
                if (!data || typeof data !== 'string') return null;

                data = data.trim();
                if (data.startsWith('data:') || data.startsWith('http://') ||
                    data.startsWith('https://') || data.startsWith('//')) {
                    return data;
                }

                // Wrap as base64
                var mime = image.mime_type || image.mime || 'image/png';
                return 'data:' + mime + ';base64,' + data;
            }

            return null;
        }

        function normalizeAudioSrc(audio) {
            if (!audio) return null;

            if (typeof audio === 'string') {
                var value = audio.trim();
                if (!value) return null;
                if (value.startsWith('data:') || value.startsWith('http://') ||
                    value.startsWith('https://') || value.startsWith('//')) {
                    return value;
                }
                if (/^[A-Za-z0-9+/]+=*$/.test(value)) {
                    return 'data:audio/wav;base64,' + value;
                }
                return value;
            }

            if (typeof audio === 'object') {
                var data = audio.src || audio.url || audio.data || audio.base64 || audio.audio || audio.audio_base64;
                if (!data || typeof data !== 'string') return null;
                var trimmed = data.trim();
                if (trimmed.startsWith('data:') || trimmed.startsWith('http://') ||
                    trimmed.startsWith('https://') || trimmed.startsWith('//')) {
                    return trimmed;
                }
                var mime = audio.mime_type || audio.mime || 'audio/wav';
                return 'data:' + mime + ';base64,' + trimmed;
            }

            return null;
        }

        function normalizeVideoSrc(video) {
            if (!video) return null;

            if (typeof video === 'string') {
                var value = video.trim();
                if (!value) return null;
                if (value.startsWith('data:') || value.startsWith('http://') ||
                    value.startsWith('https://') || value.startsWith('//')) {
                    return value;
                }
                if (/^[A-Za-z0-9+/]+=*$/.test(value)) {
                    return 'data:video/mp4;base64,' + value;
                }
                return value;
            }

            if (typeof video === 'object') {
                var data = video.src || video.url || video.data || video.base64 || video.video || video.video_base64;
                if (!data || typeof data !== 'string') return null;
                data = data.trim();
                if (data.startsWith('data:') || data.startsWith('http://') ||
                    data.startsWith('https://') || data.startsWith('//')) {
                    return data;
                }
                var mime = video.mime_type || video.mime || 'video/mp4';
                return 'data:' + mime + ';base64,' + data;
            }

            return null;
        }

        function getEventIcon(type, severity) {
            // Try event type specific icon first
            var icon = eventTypeIcons[type];
            if (icon) return icon;

            // Fall back to severity icon
            return severityIcons[severity] || severityIcons['info'];
        }

        function getSeverityClass(severity) {
            var mapping = {
                'success': 'success',
                'info': 'info',
                'warning': 'warning',
                'error': 'danger',
                'critical': 'danger',
                'danger': 'danger',
                'debug': 'secondary',
                'secondary': 'secondary'
            };
            return mapping[severity] || 'info';
        }

        function formatTimestamp(timestamp) {
            if (!timestamp) return '';

            try {
                var date = new Date(timestamp);
                if (isNaN(date.getTime())) return '';

                var hours = String(date.getHours()).padStart(2, '0');
                var minutes = String(date.getMinutes()).padStart(2, '0');
                var seconds = String(date.getSeconds()).padStart(2, '0');

                return hours + ':' + minutes + ':' + seconds;
            } catch (e) {
                return '';
            }
        }

        function escapeHtml(text) {
            if (typeof text !== 'string') return '';
            var div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        // Public API
        return {
            init: init,
            renderEvent: renderEvent
        };
    })();

    // Initialize when DOM is ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', EventRenderer.init);
    } else {
        EventRenderer.init();
    }

    // Expose globally
    window.EventRenderer = EventRenderer;

})(window);
