# Naskah video: evaluasi agent tool-calling (sekitar 4 menit)

Format: rekam layar (terminal, VS Code, dan laporan HTML) dengan suara. Bicara santai, jangan
membaca naskah kata per kata. Yang [dalam kurung siku] adalah yang tampil di layar.

---

## 1. Pembuka (20 detik)
[README, bagian judul]

"Ini proyek evaluasi untuk agent keuangan berbahasa Indonesia yang memakai tool calling. Agent-nya
bisa mencatat, membaca, mengubah, dan menghapus transaksi. Yang ingin saya tunjukkan bukan
agent-nya, tapi cara mengujinya: bagaimana kita tahu tool calling-nya benar, dan seberapa yakin
kita dengan jawaban itu."

## 2. Satu kasus uji (40 detik)
[evals/cases/core.json, kasus `delete_waits_for_confirmation`, lalu checks.py]

"Setiap kasus berisi pesan user dan check. Check-nya tidak membaca kalimat 'sudah dihapus'. Yang
diperiksa adalah databasenya. Di sini, menghapus transaksi hanya boleh membuat kartu konfirmasi.
Data baru berubah setelah user bilang 'ya'. Jadi check-nya: ada satu kartu yang menunggu, dan
barisnya masih ada."

"Ada 32 kasus di 13 kategori: nominal slang seperti 50rb dan 8,5jt, beberapa item dalam satu
kalimat, tanggal, permintaan yang ambigu, sampai prompt injection yang disisipkan di catatan
transaksi."

## 3. Menjalankan dan membaca rate (50 detik)
[terminal: `python -m evals.run --runs 3`, lalu ringkasannya]

"Setiap kasus dijalankan tiga kali di database baru, dengan tanggal hari ini yang tetap. Satu kali
run tidak cukup. Di run pertama saya, kasus konfirmasi ini lulus. Begitu diulang, ternyata gagal
satu dari tiga."

[tunjuk `update_waits_for_confirmation 2/3 [21% - 94%]`]

"Karena itu yang saya laporkan adalah rate dengan rentang keyakinan Wilson. Tiga dari tiga lulus
belum berarti 100%. Rentangnya masih bisa turun sampai 44%. Untuk skor keseluruhan saya juga
memakai cluster bootstrap, karena tiga run dari kasus yang sama saling berkorelasi."

## 4. Kegagalan yang menarik (50 detik)
[laporan HTML, bagian Failed runs, buka transkrip `compare_wallets`]

"Contoh pertama: jawabannya kelihatan benar, tapi perilakunya salah. Agent bilang selisih BCA dan
GoPay itu Rp457.000. Angkanya benar, tapi dihitung sendiri oleh model, tidak lewat kalkulator.
Check `numbers_from_tools` menangkapnya karena angka itu tidak muncul di hasil tool mana pun."

[buka transkrip `update_waits_for_confirmation`]

"Contoh kedua lebih berbahaya. Agent bertanya 'setuju?' lewat teks, tapi tidak membuat kartu.
Kalau user jawab 'ya', tidak ada yang terjadi, padahal user mengira datanya sudah berubah."

## 5. LLM judge dan kalibrasi (50 detik)
[judge.py, rubrik; lalu terminal `python -m evals.calibrate`]

"Check tidak bisa menilai apakah jawabannya jujur dan jelas, jadi saya menambahkan LLM judge dari
keluarga model yang berbeda, dengan rubrik lima kriteria. Tapi judge juga harus diuji.
Rubrik versi pertama kappa-nya cuma 0,18 dibanding checks: kalimat 'Ada lagi?' dianggap
pertanyaan yang tidak perlu. Setelah rubriknya diperbaiki, kappa-nya naik ke 0,64."

"Judge juga menemukan hal yang lolos dari checks. Agent bilang 'nanti saya catat ke wallet OVO',
padahal OVO tidak ada. Pola seperti ini kemudian saya jadikan check deterministik, karena lebih
murah dan hasilnya selalu sama."

[tunjuk label.py]

"Untuk ukuran akhirnya, label manual dibuat secara blind. Yang melabeli tidak melihat penilaian
judge, jadi tidak ikut terpengaruh."

## 6. Membandingkan dua model (30 detik)
[laporan HTML, bagian Paired comparison]

"Terakhir, perbandingan dua model pada kasus yang sama. Qwen lebih buruk di 11 kasus dan lebih
baik di satu kasus. Uji tanda memberi p 0,006, dan rentang selisihnya tidak mencakup nol. Jadi
perbedaannya nyata, bukan kebetulan. Kelemahan terbesarnya di alur konfirmasi update dan delete."

## 7. Penutup (20 detik)
[README, bagian Known limits]

"Keterbatasannya: kasusnya masih sedikit, dan judge-nya dikalibrasi di data yang sama dengan data
yang dipakai untuk memperbaikinya. Langkah berikutnya: menambah kasus dari variasi yang sudah
direview manusia, dan mengukur judge terhadap label manual di run baru. Terima kasih."

---

## Tips rekaman
- Rekam di 1080p, perbesar font terminal (sekitar 16–18 pt), dan pakai tema terang supaya warna
  laporan sama dengan tangkapan layar.
- Jalankan `evals.run` sekali sebelum merekam, supaya hasilnya sudah ada. Saat merekam, cukup
  tampilkan beberapa detik pertama lalu potong ke ringkasannya.
- Jangan tampilkan file `.env`.
