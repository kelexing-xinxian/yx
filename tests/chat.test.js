const { test, expect } = require('@playwright/test');

test.describe('硬件智能体聊天功能测试', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.waitForTimeout(3000);
  });

  test('聊天区域元素正确显示', async ({ page }) => {
    await expect(page.getByText('LangChain 硬件智能体')).toBeVisible();
  });

  test('发送按钮存在', async ({ page }) => {
    await expect(page.getByRole('button', { name: '发送' })).toBeVisible();
  });

  test('清空对话按钮存在', async ({ page }) => {
    await expect(page.getByRole('button', { name: '清空对话' })).toBeVisible();
  });

  test('示例问题存在', async ({ page }) => {
    await expect(page.getByText('Air3 如何充电？')).toBeVisible();
    await expect(page.getByText('X5 Pro 支持哪些功能？')).toBeVisible();
    await expect(page.getByText('蓝牙耳机 Air2 怎么配对？')).toBeVisible();
  });
});