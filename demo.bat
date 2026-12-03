@echo off
rem Demo BTL "Bien doi hinh hoc tren anh" - Nhom 09, XLA HK261.
rem Cach dung: demo.bat [target] [tham so them, vd --no-show --save out.png]   (khong co target: hien danh sach)
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

set "T=%~1"
if "%T%"=="" goto help
if /i "%T%"=="help" goto help
for %%G in (setup check test all scale shrink rotate border affine perspective doc doc-real doc-click sodo baocao slide trinhbay) do if /i "%T%"=="%%G" goto %%G
echo Khong co target "%T%".
goto help

:help
echo.
echo  demo.bat ^<target^>
echo.
echo  Chuan bi
echo    setup        tao .venv va cai thu vien (requirements.txt)
echo    check        in phien ban Python, OpenCV, NumPy
echo    test         chay 36 kiem thu (pytest)
echo    all          sinh lai moi hinh, bang, so lieu (run_all.py, ~20 s)
echo.
echo  Phan 2 - Co gian va noi suy
echo    scale        phong to x4 anh chu, CUBIC, so voi ban tu cai dat
echo    shrink       thu nho x0,25 anh tuong gach, AREA (het moire)
echo.
echo  Phan 3 - Xoay, affine, phoi canh
echo    rotate       xoay 45 do, mo rong khung, bien REFLECT, so sanh
echo    border       xoay 30 do + thu nho 0,6, bien WRAP
echo    affine       affine 3 diem, so sanh
echo    perspective  phoi canh 4 diem, so sanh
echo.
echo  Phan 4 - Ung dung nan chinh tai lieu
echo    doc          anh ghep co dap an, tu tim 4 goc
echo    doc-real     anh chup that (bien lai), tu tim 4 goc
echo    doc-click    anh chup that (hoa don), click tay 4 goc + Enter
echo.
echo  Tai lieu
echo    sodo         mo thu muc so do draw.io
echo    baocao       mo bao cao PDF
echo    slide        mo slide
echo.
echo    trinhbay     chay lan luot cac demo theo thu tu slide (dong cua so de sang buoc sau)
goto end

:setup
python -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
goto end

:check
"%PY%" -c "import sys, cv2, numpy; print('Python', sys.version.split()[0], '| OpenCV', cv2.__version__, '| NumPy', numpy.__version__)" || goto fail
goto end

:test
"%PY%" -m pytest || goto fail
goto end

:all
"%PY%" run_all.py || goto fail
goto end

:scale
"%PY%" demo\demo.py --op scale --fx 4 --interp cubic --image data\text.png --compare %2 %3 %4 || goto fail
goto end

:shrink
"%PY%" demo\demo.py --op scale --fx 0.25 --interp area --image data\bricks.png %2 %3 %4 || goto fail
goto end

:rotate
"%PY%" demo\demo.py --op rotate --angle 45 --interp linear --border reflect --expand --image data\astronaut.png --compare %2 %3 %4 || goto fail
goto end

:border
"%PY%" demo\demo.py --op rotate --angle 30 --scale 0.6 --border wrap --image data\coffee.png %2 %3 %4 || goto fail
goto end

:affine
"%PY%" demo\demo.py --op affine --interp linear --compare %2 %3 %4 || goto fail
goto end

:perspective
"%PY%" demo\demo.py --op perspective --interp linear --compare %2 %3 %4 || goto fail
goto end

:doc
"%PY%" demo\demo_document.py --image data\doc.jpg --auto %2 %3 %4 || goto fail
goto end

:doc-real
"%PY%" demo\demo_document.py --image data\doc_real1.jpg --auto %2 %3 %4 || goto fail
goto end

:doc-click
echo Click trai 4 goc to giay, Enter de xac nhan, r de chon lai, Esc de thoat.
"%PY%" demo\demo_document.py --image data\doc_real2.jpg %2 %3 %4 || goto fail
goto end

:sodo
start "" "%~dp0sodo"
goto end

:baocao
call :open "09_XLA_HK261_BaoCao.pdf" "Baocao"
goto end

:slide
call :open "09_XLA_HK261_Slide.pptx" "Slide"
goto end

:trinhbay
for %%G in (scale shrink rotate border affine perspective doc doc-real) do (
  echo.
  echo ===== %%G =====
  call "%~f0" %%G
)
goto end

rem Tim file o thu muc cha (ban zip nop) hoac thu muc con ..\Baocao, ..\Slide (thu muc lam bai)
:open
if exist "..\%~1" (start "" "..\%~1" & exit /b 0)
if exist "..\%~2\%~1" (start "" "..\%~2\%~1" & exit /b 0)
echo Khong tim thay %~1
exit /b 1

:fail
echo.
echo Loi khi chay target "%T%". Thu "demo.bat setup" neu chua cai thu vien.
endlocal & exit /b 1

:end
endlocal
