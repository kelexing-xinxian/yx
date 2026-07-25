const { test, expect } = require('@playwright/test');

test.describe('首页测试', () => {
  test('页面标题和品牌信息正确显示', async ({ page }) => {
    await page.goto('/');
    await expect(page).toHaveTitle(/硬件说明书智能体/);
    await expect(page.locator('.brand-tag')).toHaveText('iFlytek Hardware RAG');
    await expect(page.locator('h1')).toHaveText('硬件说明书智能体');
  });

  test('主题切换按钮存在', async ({ page }) => {
    await page.goto('/');
    const themeToggle = page.locator('.theme-toggle');
    await expect(themeToggle).toBeVisible();
    await expect(themeToggle).toBeEnabled();
  });

  test('三个标签页正确显示', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByRole('tab', { name: '硬件智能体' })).toBeVisible();
    await expect(page.getByRole('tab', { name: '语义检索' })).toBeVisible();
    await expect(page.getByRole('tab', { name: '文档管理' })).toBeVisible();
  });

  test('产品分类选择器存在', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('.segment-control')).toBeVisible();
  });
});