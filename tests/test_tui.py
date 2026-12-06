"""TUI tests (textual pilot): drive the app without a real TTY."""
import asyncio
import tempfile

from manager.tui import NetGenTui
from netgen import find_candidates
from netgen.generator import gen_folder


def _make_models(d, n=2):
    for i in range(n):
        c = find_candidates(5000, 20000, 1, seed=i + 1, arch_filter=['mlp'])[0]
        desc, code, params, inp, outp, mtype = c
        gen_folder(d, i + 1, desc, code, "M{}", params, inp, outp, mtype,
                   device_priority=['cpu'])


def test_tui_table_and_detail():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            table = app.query_one('#models-table')
            assert table.row_count == 2
            await pilot.press('down')
            await pilot.pause()
            # 光标移动即同步详情（RowHighlighted）
            assert '002' in app._detail_text and 'mlp' in app._detail_text
            app.action_detail()
            await pilot.pause()
            assert '002' in app._detail_text

    asyncio.run(_inner())


def test_tui_command_bar():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click('#cmd-input')
            await pilot.pause()
            for ch in 'info 1':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            assert '001' in app._detail_text

            for _ in range(6):
                await pilot.press('backspace')
            await pilot.pause()
            for ch in 'frobnicate':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            assert '未知指令' in '\n'.join(app._log_lines)

    asyncio.run(_inner())


def test_tui_generate_dialog_cancel():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            app.action_generate()
            await pilot.pause()
            await pilot.press('escape')
            await pilot.pause()
            assert len(app.screen_stack) == 1  # back to main screen

    asyncio.run(_inner())


def test_tui_train_subprocess_small_model():
    """Run a real 1-epoch training via the command bar (small model)."""
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d, n=1)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click('#cmd-input')
            await pilot.pause()
            for ch in 'train 001 --epochs 1':
                await pilot.press(ch)
            await pilot.press('enter')
            # wait for the subprocess worker to finish
            for _ in range(600):
                await pilot.pause(0.05)
                if not app.busy and '任务结束' in '\n'.join(app._log_lines):
                    break
            log = '\n'.join(app._log_lines)
            assert '任务结束' in log and '退出码 0' in log
            # model should now be marked trained after auto-refresh
            table = app.query_one('#models-table')
            assert 'trained' in table.get_row_at(0)[4]

    asyncio.run(_inner())


def test_tui_focus_rules():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            # 启动焦点在表格（快捷键立即可用）
            assert app.focused is app.query_one('#models-table')
            # ctrl+e 聚焦命令栏
            await pilot.press('ctrl+e')
            await pilot.pause()
            assert app.focused is app.query_one('#cmd-input')
            # escape 回表格
            await pilot.press('escape')
            await pilot.pause()
            assert app.focused is app.query_one('#models-table')

    asyncio.run(_inner())


def test_tui_sort_command():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click('#cmd-input')
            await pilot.pause()
            for ch in 'sort params':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            assert app.sort_key == 'params'
            assert '已按 params 排序' in '\n'.join(app._log_lines)
            # 无效排序键
            for _ in range(12):
                await pilot.press('backspace')
            await pilot.pause()
            for ch in 'sort banana':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            assert '排序键无效' in '\n'.join(app._log_lines)

    asyncio.run(_inner())


def test_tui_refresh_keeps_selection():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press('down')
            await pilot.pause()
            app.action_detail()
            await pilot.pause()
            sel = app._selected
            assert sel and sel.startswith('002'), sel  # folder_name 唯一标识
            app.action_refresh()  # 刷新后选中/详情保持
            await pilot.pause()
            assert app._selected == sel
            assert '002' in app._detail_text

    asyncio.run(_inner())


def test_tui_ps_and_deps_commands():
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click('#cmd-input')
            await pilot.pause()
            for ch in 'ps':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            log = '\n'.join(app._log_lines)
            assert '无运行中的训练进程' in log or 'pid' in log
            for _ in range(4):
                await pilot.press('backspace')
            await pilot.pause()
            for ch in 'deps':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            log = '\n'.join(app._log_lines)
            assert 'torch' in log and 'textual' in log

    asyncio.run(_inner())


def test_tui_params_dialog_save():
    """打开参数对话框 → 修改 → 仅保存 → config.py 更新。"""
    import os
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d, n=1)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 44)) as pilot:
            app.action_params()
            await pilot.pause()
            # 修改学习率字段
            await pilot.click('#p-lr')
            await pilot.pause()
            for _ in range(5):
                await pilot.press('backspace')
            await pilot.pause()
            for ch in '0.05':
                await pilot.press(ch)
            await pilot.pause()
            await pilot.click('#p-save')
            await pilot.pause()
            from netgen.manager import read_config
            import glob
            cfg = glob.glob(os.path.join(d, '001-*', 'config.py'))[0]
            c = read_config(cfg)
            assert c['LR'] == 0.05, c
            assert '已更新' in '\n'.join(app._log_lines)

    asyncio.run(_inner())


def test_tui_cfg_command():
    import os
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d, n=1)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click('#cmd-input')
            await pilot.pause()
            for ch in 'cfg 1':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            log = '\n'.join(app._log_lines)
            assert 'EPOCHS' in log and 'LR' in log and '训练参数' in log

    asyncio.run(_inner())


def test_tui_params_command_line_set():
    """命令栏: params 1 EPOCHS=30 直接写回 config.py。"""
    import os
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d, n=1)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click('#cmd-input')
            await pilot.pause()
            for ch in 'params 1 EPOCHS=30':
                await pilot.press(ch)
            await pilot.press('enter')
            await pilot.pause()
            from netgen.manager import read_config
            import glob
            cfg = glob.glob(os.path.join(d, '001-*', 'config.py'))[0]
            assert read_config(cfg)['EPOCHS'] == 30
            assert 'updated' in '\n'.join(app._log_lines)

    asyncio.run(_inner())


def test_tui_params_dialog_save_and_train_epochs_used():
    """参数表单设 EPOCHS=2 → 保存并训练 → 实际跑 2 epochs（config 生效）。"""
    import os
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d, n=1)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 44)) as pilot:
            app.action_params()
            await pilot.pause()
            # 设置 EPOCHS=2
            await pilot.click('#p-epochs')
            await pilot.pause()
            for _ in range(4):
                await pilot.press('backspace')
            await pilot.pause()
            for ch in '2':
                await pilot.press(ch)
            await pilot.pause()
            await pilot.click('#p-train')
            # 等待训练完成
            for _ in range(600):
                await pilot.pause(0.05)
                if not app.busy and '任务结束' in '\n'.join(app._log_lines):
                    break
            log = '\n'.join(app._log_lines)
            assert '退出码 0' in log
            # config.py 中 EPOCHS=2 已写回，且训练确实跑了 2 epochs
            import glob
            from netgen.manager import read_config
            cfg = glob.glob(os.path.join(d, '001-*', 'config.py'))[0]
            assert read_config(cfg)['EPOCHS'] == 2
            assert '2/2' in log and 'loss=' in log, log[-200:]

    asyncio.run(_inner())


def test_tui_quit_forced_while_busy():
    """busy 时第一次 q 提示，第二次强制退出。"""
    d = tempfile.mkdtemp(prefix='ngtui_')
    _make_models(d, n=1)
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            # 模拟 busy（不真正启动子进程）
            app.busy = True
            await pilot.press('q')
            await pilot.pause()
            assert app._quit_armed is True
            assert app.is_running  # 未退出
            await pilot.press('q')
            await pilot.pause()
            assert not app.is_running  # 已退出

    asyncio.run(_inner())


def test_tui_duplicate_ids_do_not_crash():
    """历史数据里同一编号出现两次时，TUI 不应崩溃（folder_name 作 key）。"""
    import os
    from netgen import find_candidates
    from netgen.generator import gen_folder
    d = tempfile.mkdtemp(prefix='ngtui_')
    for seed, arch in ((1, 'mlp'), (2, 'wide')):
        c = find_candidates(5000, 20000, 1, seed=seed, arch_filter=[arch])[0]
        gen_folder(d, 1, f"{c[0]}-dup{seed}", c[1], "M{}", c[2], c[3], c[4],
                   c[5], device_priority=['cpu'])
    app = NetGenTui(models_dir=d)

    async def _inner():
        async with app.run_test(size=(120, 40)) as pilot:
            table = app.query_one('#models-table')
            assert table.row_count == 2
            await pilot.press('down')
            await pilot.pause()
            assert app._selected and 'dup2' in app._selected

    asyncio.run(_inner())


def test_extract_flag():
    from manager.tui import _extract_flag
    rest, dev = _extract_flag(['--lrs', '0.001', '--device', 'cpu'], '--device')
    assert rest == ['--lrs', '0.001'] and dev == ['--device', 'cpu']
    rest, dev = _extract_flag(['--device=cuda,mps', '--epochs', '2'], '--device')
    assert rest == ['--epochs', '2'] and dev == ['--device', 'cuda,mps']
    rest, dev = _extract_flag(['--epochs', '2'], '--device')
    assert rest == ['--epochs', '2'] and dev == []
