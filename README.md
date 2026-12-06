# Paletindo Produksi — Mockup UI/UX

Mockup aplikasi produksi untuk CV. Paletindo Inti Makmur (palet plastik, container & lunch box).
Data di dalamnya adalah **data contoh** berbasis katalog produk paletindo.com.

Live: https://paletindoprd.semestateknologiutama.com

## Struktur
- `public/` — situs statis (docroot hosting)
  - `*.dc.html` — 11 layar + komponen menu (`Sidebar.dc.html`)
  - `support.js` — runtime mini yang menjalankan format `.dc.html` (template `{{ }}`, `<sc-for>`, `<sc-if>`, `<dc-import>`, state)
  - `index.html` — mengarahkan ke `Dashboard.dc.html` (salinan `Main.dc.html`, nama file kanvas)

## Modul
1. Pemasukan biaya raw material & data supplier
2. Daftar stok raw material
3. Pemakaian bahan baku
4. Proses produksi (Mixing → Injection Molding → Finishing → QC & Packing)
5. HPP produk & estimasi
6. Stok finish good
7. Koreksi persediaan
8. Assembling
9. Disassembling
10. Kartu persediaan

## Menjalankan lokal
```bash
python3 -m http.server 8000 --directory public
```
Buka http://localhost:8000
