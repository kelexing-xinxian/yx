const { test, expect } = require('@playwright/test');

test.describe('文档管理功能测试', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    await page.getByRole('tab', { name: '文档管理' }).click();
    await page.waitForLoadState('domcontentloaded');
    await page.waitForTimeout(2000);
  });

  test('文档管理页面标题正确显示', async ({ page }) => {
    const title = page.locator('.doc-mgmt-title');
    await expect(title.first()).toBeVisible();
    await expect(title.first()).toHaveText('文档管理');
  });

  test('上传区域存在', async ({ page }) => {
    await expect(page.getByText('上传文档')).toBeVisible();
    await expect(page.getByRole('button', { name: '开始入库' })).toBeVisible();
  });

  test('删除区域存在', async ({ page }) => {
    await expect(page.getByText('删除文档')).toBeVisible();
    await expect(page.getByRole('button', { name: '删除所选' })).toBeVisible();
  });

  test('系统健康面板存在', async ({ page }) => {
    await expect(page.getByText('系统健康')).toBeVisible();
  });
});