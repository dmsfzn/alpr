/* Helper bersama untuk semua halaman ALPR. Tidak memanggil API apa pun. */
(function () {
    'use strict';

    function esc(value) {
        return String(value == null ? '' : value).replace(/[&<>"']/g, function (c) {
            return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
        });
    }

    // "B1234XYZ" -> <span class="plate"><span>B</span> <span>1234</span> <span>XYZ</span></span>
    function plateHTML(text, size) {
        var raw = String(text == null ? '' : text).toUpperCase().replace(/[^A-Z0-9]/g, '');
        var m = raw.match(/^([A-Z]{1,2})(\d{1,4})([A-Z]{0,3})$/) || raw.match(/^(\d{3,5})([IVXL]+)$/);   // plat umum, atau plat dinas Polri (14322-VII)
        var parts = m ? [m[1], m[2], m[3]].filter(Boolean) : [raw || '-'];
        return '<span class="plate plate--' + (size || 'md') + '">' +
            parts.map(function (p) { return '<span>' + esc(p) + '</span>'; }).join(' ') + '</span>';
    }

    function isMobil(item) {
        return String((item && item.jenis_kendaraan) || '').toLowerCase() === 'mobil';
    }
    function jenisLabel(item) { return isMobil(item) ? 'Mobil' : 'Motor'; }

    var CONF = { HIGH: ['high', 'Tinggi'], MEDIUM: ['medium', 'Sedang'], LOW: ['low', 'Rendah'] };
    function confHTML(level) {
        var c = CONF[level] || ['low', esc(level || '-')];
        return '<span class="conf conf--' + c[0] + '">' + c[1] + '</span>';
    }

    // Label keyakinan untuk dibaca orang: HIGH -> Tinggi, dst.
    function confLabel(level) {
        return (CONF[level] || [null, level || '-'])[1];
    }

    // Alasan penandaan palsu. Kuncinya harus sama dengan ALASAN_PALSU di app.py
    var REASONS = { bukan_plat: 'Bukan plat', salah_baca: 'Salah baca', ganda: 'Ganda', luar_jalur: 'Di luar jalur' };
    function reasonLabel(key) { return REASONS[key] || key || '-'; }

    // Tampilkan / sembunyikan peringatan #conn-alert saat API gagal / pulih.
    function setOnline(ok) {
        var el = document.getElementById('conn-alert');
        if (el) el.classList.toggle('hidden', !!ok);
    }

    function shortTime(value) {
        return String(value || '').replace('T', ' ').slice(0, 19);
    }

    function cropUrl(path) {
        if (!path) return '';
        return '/crops/' + encodeURI(String(path).replace(/\\/g, '/'));
    }

    function updateClock() {
        var el = document.getElementById('live-clock');
        if (!el) return;
        el.textContent = new Date().toLocaleTimeString('id-ID', {
            hour: '2-digit', minute: '2-digit', second: '2-digit'
        }) + ' WIB';
    }

    window.ALPR = {
        esc: esc, plateHTML: plateHTML, isMobil: isMobil, jenisLabel: jenisLabel,
        confHTML: confHTML, confLabel: confLabel, reasonLabel: reasonLabel, setOnline: setOnline,
        shortTime: shortTime, cropUrl: cropUrl
    };

    document.addEventListener('DOMContentLoaded', function () {
        updateClock();
        setInterval(updateClock, 1000);
        document.querySelectorAll('img[data-hide-on-error]').forEach(function (img) {
            img.addEventListener('error', function () {
                if (img.dataset.hideOnError === 'parent' && img.parentNode) {
                    img.parentNode.remove();
                } else {
                    img.remove();
                }
            });
        });
    });
})();
