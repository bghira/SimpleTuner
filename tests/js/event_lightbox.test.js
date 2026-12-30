const EventLightbox = require('../../simpletuner/static/js/modules/event_lightbox.js');

test('scrubbing validation steps cancels pending originals and ignores their late events', () => {
    document.body.innerHTML = '<div id="eventList"></div>';
    const list = document.getElementById('eventList');
    window.sseManager = { addEventListener: jest.fn() };
    window.eventHandler = {
        wasCleared: () => false,
        queueReplayedEvent: row => list.prepend(row),
        matchingEventItems: list.children,
    };
    require('../../simpletuner/static/js/modules/event-renderer.js');
    for (const step of [120, 0, 7]) {
        window.EventRenderer.renderEvent('validation', {
            message: 'Validation: Lake', globalStep: step, replay: true, images: [`/samples/${step}.png`],
        });
    }

    const lightbox = new EventLightbox();
    lightbox.open(list.querySelector('button'));
    const first = lightbox.preview;
    expect(first.getAttribute('src')).toBe('/samples/7.png');
    expect(lightbox.stepSlider.value).toBe('1');
    lightbox.selectStep(0);
    const second = lightbox.preview;
    expect(second.getAttribute('src')).toBe('/samples/0.png');
    lightbox.selectStep(2);
    expect(lightbox.preview.getAttribute('src')).toBe('/samples/120.png');
    expect(first.hasAttribute('src')).toBe(false);
    expect(second.hasAttribute('src')).toBe(false);

    const loading = document.querySelector('.event-lightbox-loading');
    first.dispatchEvent(new Event('load'));
    second.dispatchEvent(new Event('error'));
    expect(loading.style.display).toBe('flex');
    expect(loading.classList.contains('failed')).toBe(false);
    lightbox.preview.dispatchEvent(new Event('load'));
    expect(loading.style.display).toBe('none');
    lightbox.close();
});

test('a replayed sample stays unique when ordinary callback IDs roll over between connections', () => {
    document.body.innerHTML = '<div id="eventList"></div>';
    const listeners = {};
    window.sseManager = { addEventListener: (type, fn) => { listeners[type] = fn; } };
    window.eventHandler = {
        wasCleared: () => false,
        queueReplayedEvent: jest.fn(),
        reconcileValidationHistory: jest.fn(),
    };
    jest.isolateModules(() => require('../../simpletuner/static/js/modules/event-renderer.js'));
    const sample = {
        type: 'training.validation', id: '0', validation_id: '0@first', is_replay: true,
        message: 'Lake', data: { global_step: 10000 }, images: ['/samples/lake.png'],
    };
    listeners['callback:validation'](sample);
    for (let id = 1; id <= 1100; ++id) listeners['callback:debug']({ id: String(id) });
    listeners['callback:validation'](sample);
    expect(window.eventHandler.queueReplayedEvent).toHaveBeenCalledTimes(1);
    listeners['validation.history']({ ids: [] });
    expect(window.eventHandler.reconcileValidationHistory).toHaveBeenCalledWith(new Set());
    // A restarted server can reuse the same numeric index.
    listeners['callback:validation']({ ...sample, validation_id: '0@second' });
    expect(window.eventHandler.queueReplayedEvent).toHaveBeenCalledTimes(2);
});
